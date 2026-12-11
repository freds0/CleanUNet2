#!/usr/bin/env python
"""Build the deliverable tables of the pending campaign from experiments/pending/{eval,cost,analysis}:

  results/pending_results.csv     one row per (system, test set); means over the files of the set; 95% percentile
                                  bootstrap intervals over utterances (10,000 resamples, numpy seed 0) for PESQ-WB and
                                  SI-SDR, from the per-file metrics.csv of evaluate.py
  results/cost.csv                inference cost (scripts/bench_infer.py) and training throughput / memory
  results/oracle.csv              D3 (scripts/analysis.py oracle)
  results/phase_error_by_band.csv D4 (scripts/analysis.py phase)

Files whose metrics failed (evaluate.py writes an `error`) are excluded from the means and counted in n_errors.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import registry as R  # noqa: E402

RES = os.path.join(R.REPO, "results")
EVAL = os.path.join(R.ROOT, "eval")
N_BOOT = 10000

COLS = ["run_id", "original_id", "description", "train_data", "params_total", "params_active", "test_set",
        "pesq_wb", "pesq_wb_ci_low", "pesq_wb_ci_high", "si_sdr", "si_sdr_ci_low", "si_sdr_ci_high", "pesq_nb", "stoi",
        "csig", "cbak", "covl", "blend_w", "blend_phase", "seed",
        "item", "pesq_wb_hp", "n_files", "n_errors", "selected_checkpoint", "blend_checkpoint"]


def boot(x, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def read_metrics(d):
    rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
    ok = [r for r in rows if not r.get("error")]
    col = lambda k: np.array([float(r[k]) for r in ok if r.get(k) not in ("", None)])  # noqa: E731
    return rows, ok, col


def seed_of(sysd):
    f = os.path.join(R.ROOT, sysd["run_id"], "config.json")
    if sysd["noisy"]:
        return ""
    if "soup" in str(sysd["checkpoint"]):
        return "soup of seeds 1-3"
    if os.path.exists(f):
        s = json.load(open(f)).get("checkpoint_seed")
        return "" if s is None else s
    return sysd["seed"]


def fmt(v, nd=4):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (round(v, nd) if isinstance(v, float) else v)


def results_table():
    out = []
    for sysd in R.SYSTEMS:
        rid = sysd["run_id"]
        cost = os.path.join(R.ROOT, "cost", f"{rid}_cuda.json")
        cost = json.load(open(cost)) if os.path.exists(cost) else {}
        for s in sysd["sets"]:
            d = os.path.join(EVAL, rid, s)
            if not os.path.exists(os.path.join(d, "metrics.csv")):
                continue
            rows, ok, col = read_metrics(d)
            r = {"run_id": rid, "original_id": sysd["original_id"], "description": sysd["description"],
                 "train_data": sysd["train_data"], "params_total": cost.get("params_total", ""),
                 "params_active": cost.get("params_active", ""), "test_set": s, "item": sysd["item"],
                 "blend_w": R.blend_weight(sysd) if sysd["blend_spec"] else "",
                 "blend_phase": sysd["blend_phase"] if sysd["blend_spec"] else ("spec" if sysd["spec_only"] else
                                                                               ("" if sysd["noisy"] else "wave")),
                 "seed": seed_of(sysd), "n_files": len(rows), "n_errors": len(rows) - len(ok),
                 "selected_checkpoint": R.resolve(sysd["checkpoint"]) or "",
                 "blend_checkpoint": R.resolve(sysd["blend_spec"]) or ""}
            for m in ("pesq_wb", "si_sdr", "pesq_nb", "stoi", "csig", "cbak", "covl", "pesq_wb_hp"):
                x = col(m)
                r[m] = fmt(float(x.mean())) if len(x) else ""
                if m in ("pesq_wb", "si_sdr") and len(x):
                    lo, hi = boot(x)
                    r[f"{m}_ci_low"], r[f"{m}_ci_high"] = fmt(lo), fmt(hi)
            out.append(r)
    with open(os.path.join(RES, "pending_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(out)
    return out


# --------------------------------------------------------------------------- training throughput
def tb_steps_per_s(dirs, manual):
    """Median of d(step)/d(wall time) between consecutive logged training steps (validation gaps excluded by the
    median), from the TensorBoard events of a run. Generator steps when the metric discriminator doubles global_step."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    rates = []
    for d in dirs:
        for ev in glob.glob(os.path.join(d, "**", "events.out.tfevents.*"), recursive=True):
            ea = EventAccumulator(ev, size_guidance={"scalars": 0})
            ea.Reload()
            tag = next((t for t in ("train/total_loss_step", "lr-AdamW") if t in ea.Tags()["scalars"]), None)
            if tag is None:
                continue
            e = ea.Scalars(tag)
            for a, b in zip(e[:-1], e[1:]):
                if b.step > a.step and b.wall_time > a.wall_time:
                    rates.append((b.step - a.step) / (b.wall_time - a.wall_time))
    if not rates:
        return None
    r = float(np.median(rates))
    return r / 2 if manual else r


# training-run directories (TensorBoard) and documented peak VRAM of the existing runs
# (ARCHITECTURES_AND_RESULTS.md 3.2 and 3.4: batch 16 x 4.096 s screens, batch 8 x 2.048 s TF-Mamba runs; 15:
# "~22.7 GB of VRAM for the waveform model" at batch 16 x 15.36 s)
TRAIN_SRC = {
    "B2_T1": ("logs/all/T1_wave_tsfm", False, 22.7), "B3_T2": ("logs/all/T2_wave_tsfm_mgan", True, None),
    "R_M1": ("logs/all/M1_wave_mamba", False, None), "R_M2": ("logs/all/M2_wave_mamba_mgan", True, None),
    "R_M2c": ("logs/all/M2c_phase", True, None), "B5_S": ("logs/all/S_spec_tsfm", False, None),
    "B6_MS": ("logs/all/MS_spec_mamba", False, None), "B8_TF-S": ("logs/screen/tf_s", False, 6.4),
    "B8_TF-M": ("logs/screen/tf_m", False, 7.9), "B8_TF-L": ("logs/screen/tf_l", False, 15.1),
    "R_TF1": ("logs/all/TF1_tfmamba_l", False, 15.1), "R_TF2": ("logs/all/TF2_tfmamba_l_mgan", True, None),
    "B1_S30": ("logs/abl/S30_s1", True, None), "B4_Z4": ("logs/abl/Z4_bi_e60_s1", True, None),
    "B7_W5": ("logs/abl/N_W5_bidir_final", False, None),
    "D1_base": ("logs/screen/base", False, 5.9), "D1_dconv": ("logs/screen/dconv", False, 16.0),
    "D1_levmamba": ("logs/screen/levmamba", False, 6.8), "D1_deepbott": ("logs/screen/deepbott", False, 6.6),
    "D1_gated": ("logs/screen/gated", False, 7.5),
}


def cost_table():
    rows = []
    for sysd in R.SYSTEMS:
        rid = sysd["run_id"]
        if sysd["noisy"]:
            continue
        g = os.path.join(R.ROOT, "cost", f"{rid}_cuda.json")
        c = os.path.join(R.ROOT, "cost", f"{rid}_cpu.json")
        g = json.load(open(g)) if os.path.exists(g) else {}
        c = json.load(open(c)) if os.path.exists(c) else {}
        notes = []
        if g.get("proxy_checkpoint"):
            notes.append("inference cost measured on a checkpoint of the same architecture (run not finished)")
        sps = vram = None
        run_dir = os.path.join(R.ROOT, rid)
        if os.path.exists(os.path.join(run_dir, "config.yaml")):          # trained in this campaign
            import yaml
            cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))
            manual = bool(((cfg.get("loss") or {}).get("metric_gan") or {}).get("weight"))
            sps = tb_steps_per_s([os.path.join(run_dir, "tb")], manual)
            vf = os.path.join(run_dir, "vram.tsv")
            if os.path.exists(vf):
                v = [float(l.split("\t")[1]) for l in open(vf) if l.split("\t")[1].strip()]
                vram = max(v) / 1024 if v else None
                notes.append("train VRAM: peak nvidia-smi memory of the training process (5-min samples)")
            if manual:
                notes.append("train steps/s: generator steps")
        elif rid in TRAIN_SRC:
            d, manual, vram = TRAIN_SRC[rid]
            sps = tb_steps_per_s([os.path.join(R.REPO, d)], manual)
            notes.append(f"train cost of the original run ({d}, TensorBoard wall times"
                         + ("; VRAM from ARCHITECTURES_AND_RESULTS.md" if vram else "") + ")")
        elif sysd["blend_spec"]:
            notes.append("blend: no training of its own (cost of the components)")
        if sysd["streaming"] and g:
            notes.append(f"streaming: algorithmic latency {g.get('latency_algorithmic_ms', 0):.1f} ms, compute "
                         f"{g.get('stream_ms_per_hop_cuda', float('nan')):.2f} ms (GPU) / "
                         f"{c.get('stream_ms_per_hop_cpu', float('nan')):.2f} ms (CPU) per 16 ms hop")
        rows.append({"run_id": rid, "macs_per_s": fmt(c.get("macs_per_s"), 0), "rtf_gpu": fmt(g.get("rtf_gpu"), 5),
                     "rtf_cpu": fmt(c.get("rtf_cpu"), 4), "peak_mem_mb": fmt(g.get("peak_mem_mb"), 1),
                     "train_steps_per_s": fmt(sps, 2), "train_vram_gb": fmt(vram, 1), "gpu_model": g.get("gpu_model", ""),
                     "cpu_model": c.get("cpu_model", ""), "params_total": g.get("params_total", ""),
                     "params_active": g.get("params_active", ""), "notes": "; ".join(notes)})
    cols = ["run_id", "macs_per_s", "rtf_gpu", "rtf_cpu", "peak_mem_mb", "train_steps_per_s", "train_vram_gb",
            "gpu_model", "cpu_model", "params_total", "params_active", "notes"]
    with open(os.path.join(RES, "cost.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    return rows


def analysis_tables():
    A = os.path.join(R.ROOT, "analysis")
    rows = []
    for f in sorted(glob.glob(os.path.join(A, "oracle_*.json"))):
        j = json.load(open(f))
        for cond, s in j["results"].items():
            rows.append({"run_id": j["run_id"], "original_id": R.BY_ID[j["run_id"]]["original_id"],
                         "test_set": j["set"], "blend_w": j["w"] if j["w"] is not None else "", "condition": cond,
                         "stft": j["stft"], "pesq_wb": fmt(s["pesq_wb"]), "pesq_wb_ci_low": fmt(s["pesq_wb_ci"][0]),
                         "pesq_wb_ci_high": fmt(s["pesq_wb_ci"][1]), "si_sdr": fmt(s["si_sdr"]),
                         "si_sdr_ci_low": fmt(s["si_sdr_ci"][0]), "si_sdr_ci_high": fmt(s["si_sdr_ci"][1]),
                         "pesq_nb": fmt(s.get("pesq_nb")), "stoi": fmt(s.get("stoi")), "csig": fmt(s.get("csig")),
                         "cbak": fmt(s.get("cbak")), "covl": fmt(s.get("covl")), "n_files": s["n_files"]})
    if rows:
        with open(os.path.join(RES, "oracle.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    rows = []
    for f in sorted(glob.glob(os.path.join(A, "phase_*.json"))):
        j = json.load(open(f))
        for b in j["bands"]:
            rows.append({"run_id": j["run_id"], "original_id": R.BY_ID[j["run_id"]]["original_id"],
                         "test_set": j["set"], "n_files": j["n_files"], "stft": j["stft"],
                         **{k: fmt(v) for k, v in b.items()}})
    if rows:
        with open(os.path.join(RES, "phase_error_by_band.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    r = results_table()
    c = cost_table()
    analysis_tables()
    print(f"{len(r)} result rows, {len(c)} cost rows")
