#!/usr/bin/env python3
"""Index studio speech by speaker and optionally render fixed Alcateia evaluation pairs."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from noise_bank import mix_at_snr  # noqa: E402


SAMPLE_RATE = 16000
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".aif", ".aiff", ".mp3"}


def audio_paths(root):
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in AUDIO_SUFFIXES and path.is_file())


def index_speech(root, metadata, speaker_dir_depth, min_seconds):
    if metadata:
        with metadata.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, delimiter="\t" if metadata.suffix.lower() == ".tsv" else ",")
            if not {"path", "speaker"}.issubset(reader.fieldnames or []):
                raise ValueError("speaker metadata requires path and speaker columns")
            records = [(root / (row["path"] or "").strip(), (row["speaker"] or "").strip()) for row in reader]
    else:
        records = []
        for path in audio_paths(root):
            parents = path.relative_to(root).parts[:-1]
            if len(parents) < speaker_dir_depth:
                raise ValueError(f"speaker directory depth exceeds the parent directories of {path}")
            records.append((path, parents[speaker_dir_depth - 1]))

    speakers = defaultdict(list)
    seen = set()
    excluded = 0
    for path, speaker in sorted(records):
        path = path.resolve()
        if not speaker or not path.is_file() or not path.is_relative_to(root):
            raise ValueError(f"expected an audio file inside the corpus root with a speaker ID: {path}")
        if path in seen:
            raise ValueError(f"duplicate speech path: {path}")
        seen.add(path)
        info = sf.info(path)
        if info.samplerate < SAMPLE_RATE or info.duration < min_seconds:
            excluded += 1
            continue
        speakers[speaker].append((path, info.samplerate, info.frames))
    if excluded:
        print(f"Excluded {excluded} files below {SAMPLE_RATE} Hz or {min_seconds:g} seconds", flush=True)
    if len(speakers) < 3:
        raise ValueError("at least three speakers with eligible audio are required for disjoint train/dev/test splits")
    return speakers


def split_speakers(speakers, seed, holdout_fraction):
    ids = sorted(speakers)
    random.Random(seed).shuffle(ids)
    count = min(max(round(len(ids) * holdout_fraction), 1), (len(ids) - 1) // 2)
    return {"train": sorted(ids[2 * count:]), "dev": sorted(ids[:count]), "test": sorted(ids[count:2 * count])}


def tsv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.reader(stream, delimiter="\t")


def noise_index(paths, seconds):
    samples = []
    for path in sorted(set(p.resolve(strict=True) for p in paths)):
        info = sf.info(path)
        if info.duration >= seconds:
            samples.append((path, info.samplerate, info.frames))
    if not samples:
        raise ValueError(f"no held-out noise is long enough for {seconds:g}-second clips")
    return samples


def heldout_noise(args):
    if args.wham_root:
        raw = {split: audio_paths(args.wham_root / directory) for split, directory in (("dev", "cv"), ("test", "tt"))}
    elif args.dev_noise_list:
        raw = {split: [Path(row[0]) for row in tsv_rows(path) if row]
               for split, path in (("dev", args.dev_noise_list), ("test", args.test_noise_list))}
    else:
        return {}

    noise = {split: noise_index(paths, args.eval_seconds) for split, paths in raw.items()}
    dev, test = ({entry[0] for entry in noise[split]} for split in ("dev", "test"))
    training = {Path(row[0]).resolve() for manifest in args.lists_dir.glob("noise_*.tsv")
                for row in tsv_rows(manifest) if row}
    if dev & test or (dev | test) & training:
        raise ValueError("held-out noise paths overlap each other or a training noise manifest")
    return noise


def read_clip(entry, size, rng):
    path, rate, frames = entry
    count = math.ceil(size * rate / SAMPLE_RATE)
    start = rng.randrange(frames - count + 1)
    audio, _ = sf.read(path, start=start, frames=count, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    return audio[:size], start


def usable_clip(audio, size):
    return len(audio) == size and np.isfinite(audio).all() and np.sqrt(np.mean(audio ** 2)) >= 1e-4


def write_tsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(rows)


def render_split(stage, split, ids, speakers, noises, args):
    rng = random.Random(f"{args.seed}:{split}")
    size = round(args.eval_seconds * SAMPLE_RATE)
    clean_dir = Path(split) / "clean"
    noisy_dir = Path(split) / "noisy"
    (stage / clean_dir).mkdir(parents=True)
    (stage / noisy_dir).mkdir(parents=True)
    pairs, identity, details = [], [], []
    for speaker in ids:
        files = [entry for entry in speakers[speaker] if entry[2] >= math.ceil(size * entry[1] / SAMPLE_RATE)]
        rng.shuffle(files)
        count = 0
        for entry in files:
            for _ in range(5):
                clean, speech_start = read_clip(entry, size, rng)
                if usable_clip(clean, size):
                    break
            else:
                continue
            for _ in range(10):
                noise_entry = rng.choice(noises)
                noise, noise_start = read_clip(noise_entry, size, rng)
                if usable_clip(noise, size):
                    break
            else:
                raise ValueError(f"could not read a non-silent noise excerpt for {split}")

            snr = args.snr_db[len(pairs) % len(args.snr_db)]
            noisy = mix_at_snr(clean, noise, snr, SAMPLE_RATE)
            scale = 0.98 / max(0.98, np.abs(clean).max(), np.abs(noisy).max())
            name = f"alcateia_{split}_{len(pairs):05d}.wav"
            clean_path = clean_dir / name
            noisy_path = noisy_dir / name
            sf.write(stage / clean_path, scale * clean, SAMPLE_RATE, subtype="PCM_24")
            sf.write(stage / noisy_path, scale * noisy, SAMPLE_RATE, subtype="PCM_24")
            clean_path, noisy_path = args.eval_dir / clean_path, args.eval_dir / noisy_path
            pairs.append(f"{clean_path}|{noisy_path}\n")
            identity.append(f"{clean_path}|{clean_path}\n")
            details.append((name, speaker, entry[0], speech_start, noise_entry[0], noise_start, snr))
            count += 1
            if count == args.eval_per_speaker:
                break
        if not count:
            raise ValueError(f"evaluation speaker {speaker!r} has no usable {args.eval_seconds:g}-second clip")
    (stage / f"{split}.csv").write_text("".join(pairs), encoding="utf-8")
    (stage / f"{split}_identity.csv").write_text("".join(identity), encoding="utf-8")
    write_tsv(stage / f"{split}_mixtures.tsv", [("file", "speaker", "speech", "speech_start_frame", "noise",
                                                 "noise_start_frame", "snr_db_p56"), *details])
    print(f"{split}: {len(pairs)} fixed mixtures and identity pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    speakers = parser.add_mutually_exclusive_group(required=True)
    speakers.add_argument("--metadata", type=Path, help="CSV/TSV with path (relative to root, or absolute) and speaker")
    speakers.add_argument("--speaker-dir-depth", type=int, help="1-based component of the directory path from root")
    parser.add_argument("--lists-dir", type=Path, required=True, help="mixture lists, including speech_alcateia.tsv")
    parser.add_argument("--eval-dir", type=Path, required=True, help="new directory for inventory and optional audio")
    parser.add_argument("--dev-noise-list", type=Path, help="held-out TSV of absolute noise paths, rates and frames")
    parser.add_argument("--test-noise-list", type=Path, help="disjoint held-out TSV in the same format")
    parser.add_argument("--wham-root", type=Path, help="directory containing the official WHAM! cv and tt splits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout-fraction", type=float, default=0.10, help="speaker fraction in each of dev and test")
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument("--eval-seconds", type=float, default=4.0)
    parser.add_argument("--eval-per-speaker", type=int, default=20)
    parser.add_argument("--snr-db", type=float, nargs="+", default=[-5.0, 0.0, 5.0, 10.0, 20.0])
    args = parser.parse_args()

    if bool(args.dev_noise_list) != bool(args.test_noise_list) or (args.wham_root and args.dev_noise_list):
        parser.error("provide both held-out noise TSVs, --wham-root, or neither for manifests only")
    if (not 0 < args.holdout_fraction < 0.5 or not math.isfinite(args.min_seconds) or args.min_seconds <= 0
            or not math.isfinite(args.eval_seconds) or args.eval_seconds < 0.5 or args.eval_per_speaker < 1
            or (args.speaker_dir_depth is not None and args.speaker_dir_depth < 1)
            or any(not math.isfinite(snr) or abs(snr) > 100 for snr in args.snr_db)):
        parser.error("invalid speaker split, duration, evaluation limit, directory depth or SNR")
    args.root, args.lists_dir, args.eval_dir = (path.expanduser().resolve()
                                                for path in (args.root, args.lists_dir, args.eval_dir))
    if not args.root.is_dir():
        parser.error(f"corpus directory does not exist: {args.root}")
    invalid_output = any(character in str(args.eval_dir) for character in "|\n\r")
    if args.eval_dir.exists() or args.eval_dir.is_relative_to(args.root) or invalid_output:
        parser.error("--eval-dir must be a new directory outside the corpus without pipe or newline characters")

    try:
        speakers = index_speech(args.root, args.metadata, args.speaker_dir_depth, args.min_seconds)
        partitions = split_speakers(speakers, args.seed, args.holdout_fraction)
        noise = heldout_noise(args)
        args.lists_dir.mkdir(parents=True, exist_ok=True)
        args.eval_dir.parent.mkdir(parents=True, exist_ok=True)
        train = [entry for speaker in partitions["train"] for entry in speakers[speaker]]
        manifest = args.lists_dir / "speech_alcateia.tsv"
        with tempfile.TemporaryDirectory(prefix=".alcateia-", dir=args.lists_dir) as scratch:
            pending = Path(scratch) / manifest.name
            write_tsv(pending, train)
            if manifest.exists() and pending.read_bytes() != manifest.read_bytes():
                raise ValueError(f"{manifest} already records a different training split")
            with tempfile.TemporaryDirectory(prefix=".alcateia-", dir=args.eval_dir.parent) as scratch_eval:
                stage = Path(scratch_eval) / "eval"
                stage.mkdir()
                for split, ids in partitions.items():
                    rows = [(speaker, *entry) for speaker in ids for entry in speakers[speaker]]
                    write_tsv(stage / f"{split}_inventory.tsv", [("speaker", "path", "sample_rate", "frames"), *rows])
                    hours = sum(frames / rate for _, _, rate, frames in rows) / 3600
                    print(f"{split}: {len(ids)} speakers, {len(rows)} files, {hours:.2f} h", flush=True)
                    if split in noise:
                        render_split(stage, split, ids, speakers, noise[split], args)
                stage.rename(args.eval_dir)
            pending.replace(manifest)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
