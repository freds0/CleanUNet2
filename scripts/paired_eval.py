#!/usr/bin/env python3
"""Report paired candidate-minus-reference differences from evaluate.py metrics.csv files.

Example:
    python scripts/paired_eval.py --ref results/tf2/dev --runs results/candidate/dev \
        --domains vb ears_wham libri2mix

The macro result gives each domain equal weight. Confidence intervals resample the
matched files in a domain jointly for the reference and candidate. Domains with
the same matched file IDs (e.g. the two DNS conditions) share the draws.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_scores(path, metrics):
    """Read finite metric values, retaining the IDs of all rows for coverage."""
    scores, file_ids = {}, set()
    with path.open(newline="") as file:
        rows = csv.DictReader(file)
        required = {"file", *metrics}
        missing = required.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in rows:
            name = row["file"]
            if not name or name in file_ids:
                raise ValueError(f"{path}: empty or duplicate file ID {name!r}")
            file_ids.add(name)
            if row.get("error") or any(not row[m] for m in metrics):
                continue
            values = [float(row[m]) for m in metrics]
            if np.isfinite(values).all():
                scores[name] = values
    return scores, file_ids


def bootstrap_means(delta, rng, resamples):
    """Resample matched file deltas in bounded batches."""
    n = len(delta)
    batches = []
    for start in range(0, resamples, 128):
        idx = rng.integers(n, size=(min(128, resamples - start), n))
        batches.append(delta[idx].mean(axis=1))
    return np.concatenate(batches)


def metric_summary(metrics, delta, boot):
    intervals = np.quantile(boot, [0.025, 0.975], axis=0).T
    return {
        metric: {"delta": float(mean), "ci95": bounds.tolist()}
        for metric, mean, bounds in zip(metrics, delta, intervals)
    }


def compare(reference, run, domains, metrics, seed, resamples):
    domain_stats, means, draws = {}, [], []
    seeds, rng = {}, np.random.default_rng(seed)
    for domain in domains:
        a, all_a = reference[domain]
        b, all_b = read_scores(run / domain / "metrics.csv", metrics)
        matched = tuple(sorted(a.keys() & b.keys()))
        if not matched:
            raise ValueError(f"{run}/{domain}: no files scored by both models")
        delta = np.asarray([b[name] for name in matched]) - np.asarray([a[name] for name in matched])
        if matched not in seeds:
            seeds[matched] = int(rng.integers(2**63))
        boot = bootstrap_means(delta, np.random.default_rng(seeds[matched]), resamples)
        mean = delta.mean(axis=0)
        pesq, si_sdr = delta[:, 0], delta[:, 1]
        domain_stats[domain] = {
            "reference_files": len(all_a),
            "candidate_files": len(all_b),
            "reference_unscored": len(all_a) - len(a),
            "candidate_unscored": len(all_b) - len(b),
            "matched_files": len(matched),
            "metrics": metric_summary(metrics, mean, boot),
            "file_counts": {
                "pesq_higher": int(np.sum(pesq > 0)),
                "si_sdr_lower": int(np.sum(si_sdr < 0)),
                "pesq_higher_si_sdr_lower": int(np.sum((pesq > 0) & (si_sdr < 0))),
                "pesq_lower_si_sdr_higher": int(np.sum((pesq < 0) & (si_sdr > 0))),
                "si_sdr_drop_over_1_db": int(np.sum(si_sdr < -1)),
            },
        }
        means.append(mean)
        draws.append(boot)
    return {
        "domains": domain_stats,
        "macro": metric_summary(metrics, np.mean(means, axis=0), np.mean(draws, axis=0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--domains", nargs="+", required=True)
    parser.add_argument("--extra-metrics", nargs="*", default=["stoi"])
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    if len(set(args.domains)) != len(args.domains):
        parser.error("--domains must be unique")
    metrics = tuple(dict.fromkeys(["pesq_wb", "si_sdr", *args.extra_metrics]))
    try:
        reference = {
            domain: read_scores(args.ref / domain / "metrics.csv", metrics)
            for domain in args.domains
        }
        comparisons = {
            str(run): compare(reference, run, args.domains, metrics, args.seed, args.resamples)
            for run in args.runs
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "reference": str(args.ref),
        "bootstrap_resamples": args.resamples,
        "bootstrap_seed": args.seed,
        "comparisons": comparisons,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
