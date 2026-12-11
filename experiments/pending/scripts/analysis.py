#!/usr/bin/env python
"""D3 (oracle resynthesis) and D4 (phase error per band) of the pending campaign.

Both use an STFT of 512 / 128 samples (32 ms Hann window, 8 ms hop, 257 bins), as the error budget of
IMPROVEMENT_PLAN.md 16.2. The system output y is exactly the one scored by evaluate.py (same build_model / enhance).

D3, per file: (a) y as is; (b) |Y| with the clean phase; (c) the clean magnitude |C| with the phase of Y. Each is
resynthesized by iSTFT and scored with evaluation.metrics.evaluate_pair (all metrics).
    python analysis.py oracle --run_id R_TF2 --set test
D4: per 500 Hz band up to 8 kHz, over all bins of all files of the set (pooled), the clean-magnitude-weighted mean
absolute wrapped phase difference |angle(Y) - angle(C)|, its weighted circular mean (the signed mean rotation), the
coherence |sum |C| e^{j d}| / sum |C| (1 = a deterministic phase relation) and the share of the clean magnitude in
the band.
    python analysis.py phase --run_id R_M2 --set test
Outputs: experiments/pending/analysis/<mode>_<run_id>_<set>.json (+ per-file csv for the oracle).
"""
import argparse
import csv
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import registry as R  # noqa: E402

sys.path.insert(0, R.REPO)
os.chdir(R.REPO)
import torch  # noqa: E402

from dataset import get_dataset_filelist, load_audio  # noqa: E402
from evaluation.metrics import evaluate_many, summarize  # noqa: E402

N_FFT, HOP = 512, 128
OUT = os.path.join(R.ROOT, "analysis")


def stft(x):
    return torch.stft(x.double(), N_FFT, HOP, window=torch.hann_window(N_FFT, dtype=torch.float64),
                      return_complex=True)


def istft(X, L):
    return torch.istft(X, N_FFT, HOP, window=torch.hann_window(N_FFT, dtype=torch.float64), length=L).float()


def system(run_id, w=None, device="cuda"):
    """(model, args) of a registry system, as run_evals.py / evaluate.py would build them."""
    from evaluate import build_model
    from cleanunet.cleanunet2 import CleanUNet2
    sysd = R.BY_ID[run_id]
    a = R.eval_args(sysd, w=w)
    if a is None:
        raise SystemExit(f"{run_id}: checkpoint or blend weight not available")
    args = types.SimpleNamespace(device=device, streaming=False, chunk_size=4096, stream_prior_std=None,
                                 stream_prior_frames=0.0, bf16=False, tta="none", condition="normal",
                                 spec_only=sysd["spec_only"], blend_model=None, blend_w=0.5,
                                 blend_phase=sysd["blend_phase"] or "wave", invert=False, config=None,
                                 architecture=None, cleanumamba=None, checkpoint=R.resolve(sysd["checkpoint"]))
    model = build_model(args).to(device).eval()
    if sysd["blend_spec"]:
        bs = R.resolve(sysd["blend_spec"])
        ck = torch.load(bs, map_location="cpu", weights_only=False)
        bm = CleanUNet2(**ck["hyper_parameters"]["model"]["architecture"])
        bm.load_cleanunet2_weights(bs)
        args.blend_model = bm.to(device).eval()
        args.blend_w = R.blend_weight(sysd) if w is None else w
    return sysd, model, args


def outputs(run_id, set_name, w=None, max_files=None):
    from evaluate import enhance
    sysd, model, args = system(run_id, w)
    pairs = get_dataset_filelist(f"filelists/{set_name}.csv")[:max_files]
    root = "/home/fred/DATASETS/VoiceBank-DEMAND-16k"
    for c_rel, n_rel in pairs:
        clean = load_audio(os.path.join(root, c_rel), 16000)
        noisy = load_audio(os.path.join(root, n_rel), 16000)
        y = enhance(model, noisy, args)
        L = min(len(clean), len(y))
        yield os.path.splitext(os.path.basename(c_rel))[0], clean[:L], y[:L]


def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)])
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def oracle(a):
    jobs, names = {"a_as_is": [], "b_est_mag_clean_phase": [], "c_clean_mag_est_phase": []}, []
    for name, c, y in outputs(a.run_id, a.set, a.w, a.max_files):
        C, Y = stft(c), stft(y)
        L = len(c)
        names.append(name)
        jobs["a_as_is"].append((c.numpy(), y.numpy()))
        jobs["b_est_mag_clean_phase"].append((c.numpy(), istft(Y.abs() * torch.exp(1j * C.angle()), L).numpy()))
        jobs["c_clean_mag_est_phase"].append((c.numpy(), istft(C.abs() * torch.exp(1j * Y.angle()), L).numpy()))
    res = {}
    for cond, j in jobs.items():
        r = evaluate_many(j, full=True, num_workers=a.workers)
        s = summarize(r)
        s.pop("by_snr", None)
        for m in ("pesq_wb", "si_sdr"):
            s[f"{m}_ci"] = boot_ci([x.get(m, np.nan) for x in r])
        res[cond] = s
        with open(os.path.join(OUT, f"oracle_{a.run_id}_{a.set}_{cond}.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            keys = ["pesq_wb", "pesq_nb", "stoi", "si_sdr", "csig", "cbak", "covl"]
            wr.writerow(["file"] + keys)
            for n, x in zip(names, r):
                wr.writerow([n] + [x.get(k, "") for k in keys])
    return {"run_id": a.run_id, "set": a.set, "w": a.w, "stft": f"{N_FFT}/{HOP} hann", "results": res}


def phase(a):
    freqs = np.arange(N_FFT // 2 + 1) * 16000 / N_FFT
    edges = np.arange(0, 8001, 500)
    band = np.clip(np.digitize(freqs, edges[1:-1]), 0, len(edges) - 2)      # 8000 Hz goes to the last band
    nb = len(edges) - 1
    w_abs, w_sum, w_vec = np.zeros(nb), np.zeros(nb), np.zeros(nb, complex)
    n = 0
    for _, c, y in outputs(a.run_id, a.set, a.w, a.max_files):
        C, Y = stft(c).numpy(), stft(y).numpy()
        d = np.angle(Y * np.conj(C))                                       # wrapped phase difference
        mag = np.abs(C)
        for b in range(nb):
            sel = band == b
            w_abs[b] += (mag[sel] * np.abs(d[sel])).sum()
            w_sum[b] += mag[sel].sum()
            w_vec[b] += (mag[sel] * np.exp(1j * d[sel])).sum()
        n += 1
    rows = []
    for b in range(nb):
        rows.append({"band_lo_hz": int(edges[b]), "band_hi_hz": int(edges[b + 1]),
                     "mean_abs_phase_err_deg": float(np.degrees(w_abs[b] / w_sum[b])),
                     "circular_mean_deg": float(np.degrees(np.angle(w_vec[b]))),
                     "coherence": float(np.abs(w_vec[b]) / w_sum[b]),
                     "clean_mag_share": float(w_sum[b] / w_sum.sum())})
    return {"run_id": a.run_id, "set": a.set, "w": a.w, "n_files": n, "stft": f"{N_FFT}/{HOP} hann", "bands": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["oracle", "phase"])
    p.add_argument("--run_id", required=True)
    p.add_argument("--set", default="test")
    p.add_argument("--w", type=float, default=None, help="blend weight (default: the system's)")
    p.add_argument("--max_files", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, f"{a.mode}_{a.run_id}_{a.set}.json")
    if os.path.exists(f) and a.max_files is None:
        print(f"exists: {f}")
        return
    with torch.no_grad():
        res = oracle(a) if a.mode == "oracle" else phase(a)
    if a.max_files is None:
        json.dump(res, open(f, "w"), indent=1)
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
