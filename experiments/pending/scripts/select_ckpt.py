#!/usr/bin/env python
"""Select the checkpoint of a finished run on the development set: the saved checkpoint with the highest val/pesq
(the run's validation set: the multi-domain dev set, or val_unseen for the VoiceBank track), ties to the later one.
Writes <run_dir>/SELECTED (repo-relative path), <run_dir>/SELECTED.json and the symlink <run_dir>/selected.ckpt.

    python experiments/pending/scripts/select_ckpt.py experiments/pending/A2_MS_MGAN
"""
import glob
import json
import os
import re
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main(run_dir):
    os.chdir(REPO)
    cands = []
    for f in glob.glob(os.path.join(run_dir, "best-*.ckpt")):
        m = re.search(r"epoch(\d+)-pesq([0-9.]+)\.ckpt$", f)
        if m:
            cands.append((float(m.group(2)), int(m.group(1)), f))
    if not cands:
        raise SystemExit(f"no best-*.ckpt in {run_dir}")
    pesq, epoch, path = max(cands)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    step = int(ck.get("global_step", -1))
    manual = bool((ck.get("hyper_parameters", {}).get("loss", {}).get("metric_gan") or {}).get("weight", 0))
    info = {"selected": path, "val_pesq": pesq, "epoch": epoch, "global_step": step,
            "generator_steps": step // 2 if manual else step,
            "note": "global_step counts both optimizers with the metric discriminator" if manual else "",
            "candidates": sorted([(c[2], c[0]) for c in cands])}
    open(os.path.join(run_dir, "SELECTED"), "w").write(path + "\n")
    json.dump(info, open(os.path.join(run_dir, "SELECTED.json"), "w"), indent=1)
    link = os.path.join(run_dir, "selected.ckpt")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.basename(path), link)
    print(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
