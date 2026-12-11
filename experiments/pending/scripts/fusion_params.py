#!/usr/bin/env python
"""D2: learned fusions of the repository, their final weights / gains, side by side with the geometric blend.

1. Locates every checkpoint (logs/**/{last,epoch*}.ckpt, the last.ckpt of each run) whose architecture has a learned
   fusion: waveform FiLM conditioning (conditioning_type film / addition with a condition), bottleneck FiLM
   (bottleneck_fusion), the fusion hub (fusion: points, post-filter P8, input estimate S5, exchange O7).
2. Static values: every scalar gate / alpha, and the RMS of the layers that start at zero (FiLM generators, fusion
   heads, post-filter output, input-estimate output, exchange projections): 0 means the fusion is still the identity.
3. Effective gain on data (--dynamic, for the systems of results/REPORT.md): on the first N VoiceBank test files, the
   relative change that each fusion module applies to its input, ||out - in|| / ||in|| (0 = identity), averaged over
   files; for the post-filter also the mean |20 log10 mask| in dB, weighted by |Y|.
Output: results/learned_fusion.csv and experiments/pending/analysis/fusion_dynamic.json.
"""
import argparse
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import registry as R  # noqa: E402

sys.path.insert(0, R.REPO)
os.chdir(R.REPO)
import numpy as np  # noqa: E402
import torch  # noqa: E402

ZERO_INIT = ("film_gen", "conditioner.alpha", "bottleneck_fusion.proj", ".head.", ".mlp.2.", "postfilter.net.5",
             "input_estimate.out", "s2w", "w2s", ".gate")


def fusion_kind(arch):
    k = []
    if arch.get("conditioning_type") not in (None, "none") and arch.get("use_spec_branch"):
        k.append(f"waveform conditioning ({arch.get('conditioning_type')}"
                 f"{', ' + arch.get('conditioning_method') if arch.get('conditioning_method') else ''})")
    if arch.get("bottleneck_fusion"):
        k.append("bottleneck FiLM")
    f = arch.get("fusion") or {}
    if f:
        pts = f.get("points") or {}
        k += [f"{p}:{(v or {}).get('op', 'postfilter' if p == 'out' else '')}" for p, v in pts.items()]
        if f.get("input_estimate"):
            k.append("input estimate (S5)")
        if f.get("exchange"):
            k.append("exchange (O7)")
    return k


def static_rows():
    rows = []
    for ck in sorted(set(glob.glob("logs/**/last.ckpt", recursive=True))):
        try:
            c = torch.load(ck, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {ck}: {e}")
            continue
        arch = (c.get("hyper_parameters") or {}).get("model", {}).get("architecture") or {}
        kind = fusion_kind(arch)
        if not kind:
            continue
        sd = c["state_dict"]
        for name, t in sd.items():
            if not any(z in name for z in ZERO_INIT) or not torch.is_floating_point(t):
                continue
            t = t.float()
            rows.append({"checkpoint": ck, "fusion": " + ".join(kind), "param": name.replace("model.", "", 1),
                         "numel": t.numel(), "value": round(float(t.item()), 6) if t.numel() == 1 else "",
                         "rms": round(float(t.pow(2).mean().sqrt()), 6), "max_abs": round(float(t.abs().max()), 6)})
        del c, sd
    return rows


def dynamic(run_ids, n_files):
    from cleanunet.cleanunet2 import Conditioner, BottleneckFusion
    from cleanunet.fusion import FusionPoint, InputEstimateFusion
    from cleanunet.postfilter import SpectralPostFilter
    from dataset import get_dataset_filelist, load_audio
    from evaluate import build_model, enhance
    import types
    pairs = get_dataset_filelist("filelists/test.csv")[:n_files]
    out = {}
    for rid in run_ids:
        sysd = R.BY_ID[rid]
        args = types.SimpleNamespace(config=None, architecture=None, cleanumamba=None, device="cuda",
                                     checkpoint=R.resolve(sysd["checkpoint"]), streaming=False, bf16=False, tta="none",
                                     condition="normal", spec_only=False, blend_model=None, invert=False)
        model = build_model(args).cuda().eval()
        stats = {}

        def hook(name):
            def f(mod, inp, o):
                x = inp[0].float()
                d = (o.float()[..., :x.shape[-1]] - x[..., :o.shape[-1]])
                stats.setdefault(name, []).append(float(d.norm() / x.norm().clamp(min=1e-12)))
                if isinstance(mod, SpectralPostFilter):
                    S = inp[3]
                    Y = S.complex_stft(x)
                    Z = S.complex_stft(o.float())
                    T = min(Y.shape[-1], Z.shape[-1])
                    g = (Z[..., :T].abs() / Y[..., :T].abs().clamp(min=1e-8)).clamp(min=1e-4)
                    w = Y[..., :T].abs()
                    stats.setdefault(name + " |gain dB|", []).append(float(((20 * g.log10()).abs() * w).sum() / w.sum()))
            return f
        hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
              if isinstance(m, (Conditioner, BottleneckFusion, FusionPoint, InputEstimateFusion, SpectralPostFilter))]
        for c_rel, n_rel in pairs:
            noisy = load_audio(os.path.join("/home/fred/DATASETS/VoiceBank-DEMAND-16k", n_rel), 16000)
            enhance(model, noisy, args)
        for h in hs:
            h.remove()
        out[rid] = {k: float(np.mean(v)) for k, v in stats.items()}
        print(rid, json.dumps(out[rid]), flush=True)
        del model
        torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dynamic", nargs="*", default=["C5_CleanUNet2_E0", "C5_CleanUNet2_Mamba", "C5_RX_C3_s1",
                                                     "C5_RX_C3_s2", "C5_RX_C3_s3", "D2_RX_P3_s1"])
    p.add_argument("--n_files", type=int, default=100)
    a = p.parse_args()
    rows = static_rows()
    with open(os.path.join(R.REPO, "results", "learned_fusion.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["checkpoint", "fusion", "param", "numel", "value", "rms", "max_abs"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} fusion parameters in {len(set(r['checkpoint'] for r in rows))} checkpoints")
    with torch.no_grad():
        d = dynamic(a.dynamic, a.n_files)
    os.makedirs(os.path.join(R.ROOT, "analysis"), exist_ok=True)
    json.dump(d, open(os.path.join(R.ROOT, "analysis", "fusion_dynamic.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
