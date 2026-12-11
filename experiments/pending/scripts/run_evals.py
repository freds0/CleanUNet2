#!/usr/bin/env python
"""Evaluate the systems of experiments/pending/registry.py under the single protocol of the campaign.

For each system: (1) if its blend weight is "dev", score the grid w = 0, 0.05, ..., 1 on its development set with
evaluate.py --fast and keep the w with the highest mean PESQ-WB (mean of the per-domain means for the multi-domain
dev set), written to eval/<run_id>/W; (2) evaluate.py --band_limited (all metrics) on the five test sets into
eval/<run_id>/<set>/ (metrics.csv per file + summary.json). Finished outputs are skipped, systems whose checkpoint is
not selected yet are skipped, so the script can be re-run at any time. It writes experiments/pending/<run_id>/config.json
(checkpoints, evaluate.py arguments, seed and training log of the evaluated model) and appends the wall time of every
evaluate.py call to eval/timing.tsv.

    python experiments/pending/scripts/run_evals.py --items B1 B2 ... [--workers 8] [--dev_too]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import registry as R  # noqa: E402

PY = sys.executable
EVAL = os.path.join(R.ROOT, "eval")


def gpu_free_mib():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                           text=True).split()[0])
    except Exception:
        return 10 ** 6


def wait_gpu(mib=4000):
    while gpu_free_mib() < mib:
        time.sleep(30)


def run_eval(out, args, filelist, workers, extra=()):
    """One evaluate.py call; skipped when out/summary.json exists. Returns True when the summary exists after it."""
    if os.path.exists(os.path.join(out, "summary.json")):
        return True
    os.makedirs(out, exist_ok=True)
    wait_gpu()
    cmd = [PY, "evaluate.py", *args, "--filelist", f"filelists/{filelist}.csv", "--out_dir", out,
           "--workers", str(workers), *extra]
    t = time.time()
    with open(out + ".log", "w") as fh:
        rc = subprocess.call(cmd, cwd=R.REPO, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t
    with open(os.path.join(EVAL, "timing.tsv"), "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{os.path.relpath(out, EVAL)}\t{dt:.1f}\t{rc}\n")
    if rc != 0:
        print(f"[FAILED] {out} (exit {rc}, see {out}.log)", flush=True)
    return os.path.exists(os.path.join(out, "summary.json"))


def mean_pesq(dirs):
    vals = [json.load(open(os.path.join(d, "summary.json")))["summary"]["pesq_wb"] for d in dirs]
    return sum(vals) / len(vals)


def pick_w(sysd, workers):
    """Grid search of the blend weight on the development set; writes eval/<run_id>/W and dev_grid.json."""
    rid = sysd["run_id"]
    wf = os.path.join(EVAL, rid, "W")
    if os.path.exists(wf):
        return True
    grid = {}
    for w in R.W_GRID:
        args = R.eval_args(sysd, w=w)
        if args is None:
            return False
        dirs = [os.path.join(EVAL, rid, "dev_grid", f"w{w:.2f}", d) for d in R.DEV[sysd["dev"]]]
        if not all(run_eval(d, args, dl, workers, ["--fast"]) for d, dl in zip(dirs, R.DEV[sysd["dev"]])):
            return False
        grid[w] = mean_pesq(dirs)
    best = max(grid, key=lambda w: (grid[w], -abs(w - 0.5)))
    json.dump({"dev": sysd["dev"], "criterion": "mean PESQ-WB (mean of per-domain means)",
               "grid": grid, "best_w": best}, open(os.path.join(EVAL, rid, "dev_grid.json"), "w"), indent=1)
    open(wf, "w").write(f"{best}\n")
    print(f"[W] {rid}: w = {best} (dev PESQ-WB {grid[best]:.4f})", flush=True)
    return True


def write_config(sysd):
    """experiments/pending/<run_id>/config.json: what was evaluated, with seed and training log."""
    import torch
    rid = sysd["run_id"]
    d = os.path.join(R.ROOT, rid)
    os.makedirs(d, exist_ok=True)
    info = {k: sysd[k] for k in ("run_id", "original_id", "item", "description", "train_data", "dev")}
    info["evaluate_args"] = R.eval_args(sysd)
    info["blend_w"] = R.blend_weight(sysd) if sysd["blend_spec"] else None
    info["protocol"] = "evaluate.py --band_limited (all metrics), test sets: " + ", ".join(sysd["sets"])
    for key in ("checkpoint", "blend_spec"):
        ck = R.resolve(sysd[key])
        if not ck:
            continue
        hp = torch.load(os.path.join(R.REPO, ck), map_location="cpu", weights_only=False)
        info[key] = ck
        info[f"{key}_seed"] = hp.get("hyper_parameters", {}).get("seed")
        info[f"{key}_global_step"] = hp.get("global_step")
        run_dir = os.path.dirname(ck)
        logs = [run_dir + ".log", os.path.join(os.path.dirname(run_dir), "train.log"),
                os.path.join(run_dir, "train.log")]
        info[f"{key}_train_log"] = next((l for l in logs if os.path.exists(os.path.join(R.REPO, l))), None)
        del hp
    json.dump(info, open(os.path.join(d, "config.json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--items", nargs="*", default=None, help="registry items (A1, B2, ...) or run_ids")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dev_too", nargs="*", default=[], help="run_ids also scored on their development set")
    a = p.parse_args()
    os.makedirs(EVAL, exist_ok=True)
    for sysd in R.SYSTEMS:
        rid = sysd["run_id"]
        if a.items and sysd["item"] not in a.items and rid not in a.items:
            continue
        if sysd["blend_w"] == "dev" and not pick_w(sysd, a.workers):
            print(f"[SKIP] {rid}: checkpoint not available yet", flush=True)
            continue
        args = R.eval_args(sysd)
        if args is None:
            print(f"[SKIP] {rid}: checkpoint not available yet", flush=True)
            continue
        if not sysd["noisy"]:
            write_config(sysd)
        sets = list(sysd["sets"]) + (R.DEV[sysd["dev"]] if rid in a.dev_too else [])
        for s in sets:
            run_eval(os.path.join(EVAL, rid, s), args, s, a.workers, ["--band_limited"])
        print(f"[DONE] {rid}", flush=True)


if __name__ == "__main__":
    main()
