"""Summarize paired task-aware and random FedSCORE runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_rel


def describe(values: list[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    half = 0.0
    if len(array) > 1:
        half = float(t.ppf(0.975, len(array) - 1) * std / np.sqrt(len(array)))
    return {
        "mean": mean,
        "sample_std": std,
        "t95_ci": [mean - half, mean + half],
        "values": array.tolist(),
    }


def load_runs(paths: list[Path]) -> dict[int, dict[str, object]]:
    result = {}
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        result[int(run["config"]["seed"])] = run
    return result


def paired(left: list[float], right: list[float]) -> dict[str, object]:
    differences = (np.asarray(left) - np.asarray(right)).tolist()
    result = describe(differences)
    if len(left) > 1 and np.std(differences, ddof=1) > 0:
        result["paired_t_p_two_sided"] = float(ttest_rel(left, right).pvalue)
    else:
        result["paired_t_p_two_sided"] = 1.0
    result["all_positive"] = bool(np.all(np.asarray(differences) > 0))
    result["mean_exceeds_2_points"] = bool(np.mean(differences) > 0.02)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", nargs="+", type=Path, required=True)
    parser.add_argument("--random", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = load_runs(args.task)
    random = load_runs(args.random)
    seeds = sorted(set(task) & set(random))
    if not seeds:
        raise ValueError("no paired seeds")
    task_values = [float(task[seed]["results"]["fedscore"]) for seed in seeds]
    random_values = [float(random[seed]["results"]["fedscore"]) for seed in seeds]
    task_global = [
        float(task[seed]["results"]["fedscore_global"]) for seed in seeds
    ]
    result = {
        "seeds": seeds,
        "task_aware": describe(task_values),
        "random": describe(random_values),
        "task_aware_global": describe(task_global),
        "task_minus_random": paired(task_values, random_values),
        "task_scene_gain": paired(task_values, task_global),
        "selection": {
            "task": [task[seed]["selected"] for seed in seeds],
            "random": [random[seed]["selected"] for seed in seeds],
        },
        "runtime_seconds": {
            "task": describe(
                [float(task[seed]["diagnostics"]["runtime_seconds"]) for seed in seeds]
            ),
            "random": describe(
                [float(random[seed]["diagnostics"]["runtime_seconds"]) for seed in seeds]
            ),
        },
        "sources": {
            "task": [str(path.resolve()) for path in args.task],
            "random": [str(path.resolve()) for path in args.random],
        },
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
