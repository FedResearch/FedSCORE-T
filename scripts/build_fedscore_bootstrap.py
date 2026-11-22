"""Paired sample bootstrap for task-aware versus random d=64 predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fedh_bcp.metrics import mean_average_precision


DATASETS = ("voc2012", "voc2007", "coco2017", "nuswide")


def bootstrap_dataset(
    task_path: Path,
    random_path: Path,
    resamples: int,
    seed: int,
) -> dict[str, object]:
    task = np.load(task_path, allow_pickle=False)
    random = np.load(random_path, allow_pickle=False)
    targets = np.asarray(task["targets"])
    task_scores = np.asarray(task["scores"])
    random_scores = np.asarray(random["scores"])
    np.testing.assert_array_equal(targets, random["targets"])
    task.close()
    random.close()
    observed = mean_average_precision(targets, task_scores) - mean_average_precision(
        targets, random_scores
    )
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = rng.integers(0, len(targets), size=len(targets))
        differences[index] = mean_average_precision(
            targets[sample], task_scores[sample]
        ) - mean_average_precision(targets[sample], random_scores[sample])
    return {
        "observed_difference": float(observed),
        "bootstrap_mean": float(differences.mean()),
        "percentile_95_ci": np.quantile(differences, [0.025, 0.975]).tolist(),
        "probability_nonpositive": float(np.mean(differences <= 0)),
        "resamples": resamples,
        "seed": seed,
        "task_source": str(task_path.resolve()),
        "random_source": str(random_path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("outputs/ccfb_full/predictions"))
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2606)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/ccfb_full/bootstrap.json")
    )
    args = parser.parse_args()
    report = {}
    for offset, dataset in enumerate(DATASETS):
        report[dataset] = bootstrap_dataset(
            args.predictions / f"{dataset}_task_aware_d64_s7.npz",
            args.predictions / f"{dataset}_random_d64_s7.npz",
            args.resamples,
            args.seed + offset,
        )
        print(dataset, report[dataset], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
