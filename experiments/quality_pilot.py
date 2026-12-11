#!/usr/bin/env python3
"""Train and evaluate matched TF2 fine-tunes from the repository root."""

import argparse
import fcntl
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config_utils import load_config  # noqa: E402
from scripts.compare_runs import read_metrics  # noqa: E402

ARMS = ("tf2", "continuation", "gain", "si_sdr", "alcateia", "additive")
DEV = {
    "vb": "dev_multi_vb",
    "ears_wham": "dev_multi_ears_wham",
    "libri2mix": "dev_multi_libri2mix",
}
TEST = {
    "vb": "test",
    "vctk_unseen": "vctk_unseen",
    "dns_no_reverb": "dns2020_no_reverb",
    "dns_with_reverb": "dns2020_with_reverb",
    "ears_wham": "ears_wham_test",
    "libri2mix": "libri2mix_test",
}
METRICS = ("pesq_wb", "pesq_wb_hp", "si_sdr", "stoi")


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty file: {path}")
    return path


def config_for(args, arm, run_dir):
    cfg = load_config(str(ROOT / "configs/all_data/TF2_quality_pilot.yaml"))
    cfg["seed"] = args.seed
    cfg["model"]["init"]["full_checkpoint"] = str(args.checkpoint)
    cfg["loss"]["metric_gan"]["init_checkpoint"] = str(args.checkpoint)
    cfg["trainer"]["max_epochs"] = args.epochs
    cfg["data"]["data_dir"] = str(args.data_dir)
    cfg["data"]["val_list_path"] = str(args.filelists_dir / "dev_multi.csv")
    data = cfg["data"]["mixture"]
    data.update(lists_dir=str(args.lists_dir), worker_stderr=str(run_dir / "worker_stderr.log"),
                epoch_size=args.steps_per_epoch * cfg["data"]["batch_size"])
    cfg["callbacks"]["best_checkpoint"]["dirpath"] = str(run_dir)
    cfg["logger"]["tensorboard"].update(save_dir=str(run_dir), name="tensorboard")
    if arm == "gain":
        cfg["model"]["architecture"]["cleanspecnet_params"]["residual_gain_limit"] = 0.3 * math.log(2)
    if arm == "additive":
        cfg["model"]["architecture"]["cleanspecnet_params"]["additive_residual_limit"] = 0.5
    if arm == "si_sdr":
        cfg["loss"]["spec_terms"]["si_sdr"] = 0.02
    if arm == "alcateia":
        speech = data["mix"]["speech"]
        data["mix"]["speech"] = {name: 0.8 * weight for name, weight in speech.items()}
        data["mix"]["speech"]["alcateia"] = 0.20
    return cfg


def check_pairs(filelist, data_dir):
    for line in require_file(filelist).read_text().splitlines():
        if line.strip():
            clean, noisy = line.split("|")
            require_file(data_dir / clean)
            require_file(data_dir / noisy)


def check_training_inputs(cfg):
    mixture = cfg["data"]["mixture"]
    lists = Path(mixture["lists_dir"])
    mix = mixture["mix"]
    names = {
        "pairs": mixture["pairs"],
        "speech": mix["speech"],
        "noise": set(mix["noise"]) - {"babble"},
        "rir": mix["rir"],
    }
    fingerprints = {}
    for kind, sources in names.items():
        for name in sorted(sources):
            path = require_file(lists / f"{kind}_{name}.tsv")
            with path.open() as fh:
                fields = fh.readline().rstrip("\n").split("\t")
            for audio in fields[:-2]:
                require_file(Path(audio))
            fingerprints[path.name] = digest(path)
    validation = Path(cfg["data"]["val_list_path"])
    check_pairs(validation, Path(cfg["data"]["data_dir"]))
    fingerprints[validation.name] = digest(validation)
    return fingerprints


def run(command, log):
    print(f"Running {command[0]} {command[1]} • {log}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def train_arm(args, arm, run_dir, source_hash):
    cfg = config_for(args, arm, run_dir)
    if args.phase == "plan":
        print(yaml.safe_dump({"arm": arm, "config": cfg}, sort_keys=False))
        return
    input_hashes = check_training_inputs(cfg)
    config_path = run_dir / "config.yaml"
    meta_path = run_dir / "source.json"
    updates = args.epochs * args.steps_per_epoch
    metadata = {"source_sha256": source_hash, "generator_updates": updates, "input_lists_sha256": input_hashes}
    config_text = yaml.safe_dump(cfg, sort_keys=False)
    if config_path.exists() and config_path.read_text() != config_text:
        raise SystemExit(f"Resolved config changed for {run_dir}. Use a new output directory.")
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise SystemExit(f"Source checkpoint, budget or data lists changed for {run_dir}. Use a new output directory.")
    config_path.write_text(config_text)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    final = run_dir / "last.ckpt"
    done = run_dir / "completed.json"
    if done.exists():
        if json.loads(done.read_text())["checkpoint_sha256"] != digest(require_file(final)):
            raise SystemExit(f"Checkpoint changed for completed run: {run_dir}")
        return
    command = [sys.executable, "train.py", "--config", str(config_path)]
    if final.is_file():
        command.append(f"resume_from_checkpoint={json.dumps(str(final))}")
    run(command, run_dir / "train.log")
    import torch

    saved = torch.load(require_file(final), map_location="cpu", weights_only=False)
    if int(saved["state_dict"]["mgan_step"]) != updates or saved["global_step"] != 2 * updates:
        raise SystemExit(f"{final} does not have the expected number of generator and discriminator updates.")
    done.write_text(json.dumps({"checkpoint_sha256": digest(final)}, indent=2) + "\n")


def evaluate_arm(args, arm, run_dir, source_hash):
    checkpoint = args.checkpoint
    checkpoint_hash = source_hash
    if arm != "tf2":
        source = json.loads(require_file(run_dir / "source.json").read_text())
        if source["source_sha256"] != source_hash:
            raise SystemExit(f"Run {run_dir} was initialized from a different TF2 checkpoint.")
        checkpoint = require_file(run_dir / "last.ckpt")
        completed = json.loads(require_file(run_dir / "completed.json").read_text())
        checkpoint_hash = digest(checkpoint)
        if completed["checkpoint_sha256"] != checkpoint_hash:
            raise SystemExit(f"Checkpoint changed for completed run: {run_dir}")
    domains = DEV if args.phase == "dev" else TEST
    lists = {name: args.filelists_dir / f"{stem}.csv" for name, stem in domains.items()}
    if args.alcateia_eval_dir:
        lists["alcateia"] = args.alcateia_eval_dir / f"{args.phase}.csv"
        lists["alcateia_identity"] = args.alcateia_eval_dir / f"{args.phase}_identity.csv"
    for filelist in lists.values():
        check_pairs(filelist, args.data_dir)
    device = args.eval_device
    for domain, filelist in lists.items():
        out = run_dir / args.phase / domain
        out.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "evaluate.py", "--checkpoint", str(checkpoint), "--spec_only",
                   "--band_limited", "--filelist", str(filelist), "--data_dir", str(args.data_dir),
                   "--device", device, "--workers", str(args.eval_workers), "--out_dir", str(out)]
        run(command, out / "evaluate.log")
        provenance = {"checkpoint_sha256": checkpoint_hash, "filelist_sha256": digest(filelist)}
        (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        counts = [len(read_metrics(out / "metrics.csv", metric)) for metric in METRICS]
        print(f"{arm}/{domain}: valid pairs for WB, WB >100 Hz, SI-SDR, STOI: {counts}", flush=True)
        if not min(counts):
            raise SystemExit(f"At least one metric has no valid scores: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "train", "dev", "test"))
    parser.add_argument("--checkpoint", required=True, type=lambda p: Path(p).expanduser().resolve(),
                        help="Original TF2 Lightning checkpoint with generator and MetricGAN discriminator weights.")
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument("--seed", default=1234, type=int)
    parser.add_argument("--epochs", default=2, type=int)
    parser.add_argument("--steps-per-epoch", default=2500, type=int, help="Generator updates per epoch.")
    parser.add_argument("--out-dir", type=Path, default=Path("logs/quality_pilot"))
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "DATASETS/VoiceBank-DEMAND-16k")
    parser.add_argument("--lists-dir", type=Path, default=Path.home() / "DATASETS_CleanUNet/_lists")
    parser.add_argument("--filelists-dir", type=Path, default=ROOT / "filelists")
    parser.add_argument("--alcateia-eval-dir", type=Path)
    parser.add_argument("--eval-device", default="cuda")
    parser.add_argument("--eval-workers", default=8, type=int)
    args = parser.parse_args()
    for name in ("out_dir", "data_dir", "lists_dir", "filelists_dir", "alcateia_eval_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    if min(args.epochs, args.steps_per_epoch, args.eval_workers) < 1:
        parser.error("Epochs, steps per epoch and evaluation workers must be positive.")
    if args.phase == "test" and not args.arm:
        parser.error("Pass the arms selected on dev explicitly with --arm.")
    arms = args.arm or (ARMS[:4] if args.phase == "dev" else ARMS[1:4])
    if args.phase in ("plan", "train") and "tf2" in arms:
        parser.error("The original TF2 is evaluated as-is. Use continuation as the training control.")
    if args.phase != "plan":
        require_file(args.checkpoint)
    source_hash = digest(args.checkpoint) if args.phase != "plan" else None
    for arm in dict.fromkeys(arms):
        run_dir = args.out_dir / ("tf2" if arm == "tf2" else f"{arm}_s{args.seed}")
        if args.phase == "plan":
            train_arm(args, arm, run_dir, source_hash)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"Another process is using {run_dir}.")
            if args.phase == "train":
                train_arm(args, arm, run_dir, source_hash)
            else:
                evaluate_arm(args, arm, run_dir, source_hash)


if __name__ == "__main__":
    main()
