"""Resumable RN50 experiment matrix for FedSCORE-T.

The runner uses subprocesses so each job releases feature arrays and BLAS state
on completion. Existing valid JSON artifacts are skipped, making interruption
and restart safe.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedh_bcp.sketch import byte_matched_random_dimension


SEEDS = (7, 17, 27, 37, 47)
PROJECTION_SEEDS = (2606, 2616, 2626, 2636, 2646)
INPUT_DIM = 1024
DEFAULT_REGIMES_PER_CLIENT = 3
DATASETS = {
    "voc2012": (
        Path("data/features/voc2012_train_rn50.npz"),
        Path("data/features/voc2012_val_rn50.npz"),
        20,
    ),
    "voc2007": (
        Path("data/features/voc2007_trainval_rn50.npz"),
        Path("data/features/voc2007_test_rn50.npz"),
        20,
    ),
    "coco2017": (
        Path("data/features/coco2017_train_rn50.npz"),
        Path("data/features/coco2017_val_rn50.npz"),
        80,
    ),
    "nuswide": (
        Path("data/features/nuswide_database_rn50.npz"),
        Path("data/features/nuswide_test_rn50.npz"),
        21,
    ),
}


@dataclass(frozen=True)
class Job:
    suite: str
    name: str
    arguments: tuple[str, ...]
    output: Path
    scores_output: Path | None = None


def base_arguments(dataset: str, seed: int) -> list[str]:
    train, validation, _ = DATASETS[dataset]
    return [
        "--train",
        str(train),
        "--validation",
        str(validation),
        "--seed",
        str(seed),
        "--quiet",
    ]


def make_job(
    root: Path,
    suite: str,
    dataset: str,
    seed: int,
    stem: str,
    extra: list[str],
    scores: bool = False,
) -> Job:
    output = root / suite / f"{dataset}_{stem}_s{seed}.json"
    scores_output = (
        root / "predictions" / f"{dataset}_{stem}_s{seed}.npz" if scores else None
    )
    arguments = base_arguments(dataset, seed) + extra + ["--output", str(output)]
    if scores_output is not None:
        arguments += ["--scores-output", str(scores_output)]
    return Job(suite, f"{dataset}/{stem}/s{seed}", tuple(arguments), output, scores_output)


def budget_jobs(root: Path) -> list[Job]:
    jobs = []
    for dataset in DATASETS:
        for dimension in (32, 64, 128, 256):
            for mode in ("random", "task_aware"):
                for seed in SEEDS:
                    jobs.append(
                        make_job(
                            root,
                            "budget",
                            dataset,
                            seed,
                            f"{mode}_d{dimension}",
                            [
                                "--projection-mode",
                                mode,
                                "--projection-dim",
                                str(dimension),
                                "--task-rank",
                                "64",
                            ],
                            scores=dimension == 64 and seed == 7,
                        )
                    )
    return jobs


def byte_match_jobs(root: Path) -> list[Job]:
    """Random controls whose total uplink matches task-aware d=32/64."""

    jobs = []
    for dataset, (_, _, classes) in DATASETS.items():
        for task_dimension in (32, 64):
            random_dimension = byte_matched_random_dimension(
                INPUT_DIM,
                classes,
                task_dimension,
                num_clients=8,
                regimes_per_client=DEFAULT_REGIMES_PER_CLIENT,
            )
            for seed in SEEDS:
                jobs.append(
                    make_job(
                        root,
                        "byte_match",
                        dataset,
                        seed,
                        f"random_match_taskd{task_dimension}_d{random_dimension}",
                        [
                            "--projection-mode",
                            "random",
                            "--projection-dim",
                            str(random_dimension),
                            "--task-rank",
                            "64",
                        ],
                        scores=task_dimension == 64 and seed == 7,
                    )
                )
    return jobs


def component_jobs(root: Path) -> list[Job]:
    jobs = []
    for dataset in DATASETS:
        for seed in SEEDS:
            jobs.append(
                make_job(
                    root,
                    "components",
                    dataset,
                    seed,
                    "task_d64_noclip",
                    [
                        "--projection-mode",
                        "task_aware",
                        "--projection-dim",
                        "64",
                        "--task-rank",
                        "64",
                        "--no-clip-fusion",
                    ],
                )
            )
    return jobs


def shuffled_label_jobs(root: Path) -> list[Job]:
    """Mechanism control: destroy feature-label pairing only in Round 1."""

    jobs = []
    for dataset in DATASETS:
        for seed in SEEDS:
            jobs.append(
                make_job(
                    root,
                    "shuffled_labels",
                    dataset,
                    seed,
                    "task_d64_shuffled_labels",
                    [
                        "--projection-mode",
                        "task_aware",
                        "--projection-label-mode",
                        "shuffled",
                        "--projection-dim",
                        "64",
                        "--task-rank",
                        "64",
                    ],
                )
            )
    return jobs


def random_seed_jobs(root: Path) -> list[Job]:
    """Replicate the d=64 random control over independent sketch seeds."""

    jobs = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for projection_seed in PROJECTION_SEEDS:
                jobs.append(
                    make_job(
                        root,
                        "random_seeds",
                        dataset,
                        seed,
                        f"random_d64_p{projection_seed}",
                        [
                            "--projection-mode",
                            "random",
                            "--projection-dim",
                            "64",
                            "--projection-seed",
                            str(projection_seed),
                        ],
                    )
                )
    return jobs


def structured_baseline_jobs(root: Path) -> list[Job]:
    """Regularized CCA: strong supervised, higher-communication control."""

    jobs = []
    for dataset in DATASETS:
        for seed in SEEDS:
            jobs.append(
                make_job(
                    root,
                    "structured_baseline",
                    dataset,
                    seed,
                    "cca_d64",
                    [
                        "--projection-mode",
                        "cca",
                        "--projection-dim",
                        "64",
                        "--task-rank",
                        "64",
                        "--cca-feature-ridge",
                        "0.1",
                        "--cca-label-ridge",
                        "0.1",
                    ],
                )
            )
    return jobs


def coverage_jobs(root: Path) -> list[Job]:
    jobs = []
    for dataset in DATASETS:
        for coverage, offsets in ((1, (0,)), (2, (0, 1)), (4, (0, 1, 2, 3))):
            for mode in ("random", "task_aware"):
                for seed in SEEDS:
                    jobs.append(
                        make_job(
                            root,
                            "coverage",
                            dataset,
                            seed,
                            f"{mode}_coverage{coverage}",
                            [
                                "--projection-mode",
                                mode,
                                "--projection-dim",
                                "64",
                                "--task-rank",
                                "64",
                                "--stage-offsets",
                                *map(str, offsets),
                            ],
                        )
                    )
    return jobs


def client_jobs(root: Path) -> list[Job]:
    jobs = []
    for dataset in DATASETS:
        for clients in (4, 16):
            for mode in ("random", "task_aware"):
                for seed in SEEDS:
                    jobs.append(
                        make_job(
                            root,
                            "clients",
                            dataset,
                            seed,
                            f"{mode}_clients{clients}",
                            [
                                "--projection-mode",
                                mode,
                                "--projection-dim",
                                "64",
                                "--task-rank",
                                "64",
                                "--num-clients",
                                str(clients),
                            ],
                        )
                    )
    return jobs


def participation_jobs(root: Path) -> list[Job]:
    jobs = []
    for dataset in DATASETS:
        for fraction in (0.25, 0.5, 0.75):
            code = int(100 * fraction)
            for mode in ("random", "task_aware"):
                for seed in SEEDS:
                    jobs.append(
                        make_job(
                            root,
                            "participation",
                            dataset,
                            seed,
                            f"{mode}_participation{code}",
                            [
                                "--projection-mode",
                                mode,
                                "--projection-dim",
                                "64",
                                "--task-rank",
                                "64",
                                "--client-fraction",
                                str(fraction),
                            ],
                        )
                    )
    return jobs


def rank_jobs(root: Path) -> list[Job]:
    jobs = []
    for dataset, (_, _, classes) in DATASETS.items():
        ranks = sorted({4, 8, min(16, classes), min(32, classes), min(64, classes)})
        for rank in ranks:
            for seed in SEEDS:
                jobs.append(
                    make_job(
                        root,
                        "rank",
                        dataset,
                        seed,
                        f"task_d64_rank{rank}",
                        [
                            "--projection-mode",
                            "task_aware",
                            "--projection-dim",
                            "64",
                            "--task-rank",
                            str(rank),
                        ],
                    )
                )
    return jobs


def sensitivity_jobs(root: Path) -> list[Job]:
    jobs = []
    for dataset in ("voc2012", "coco2017"):
        for projection_seed in (2606, 2616, 2626, 2636, 2646):
            jobs.append(
                make_job(
                    root,
                    "sensitivity",
                    dataset,
                    7,
                    f"task_d64_projection{projection_seed}",
                    [
                        "--projection-mode",
                        "task_aware",
                        "--projection-dim",
                        "64",
                        "--task-rank",
                        "64",
                        "--projection-seed",
                        str(projection_seed),
                    ],
                )
            )
        for shrinkage in (100.0, 500.0, 1000.0, 2000.0, 5000.0):
            jobs.append(
                make_job(
                    root,
                    "sensitivity",
                    dataset,
                    7,
                    f"task_d64_shrink{int(shrinkage)}",
                    [
                        "--projection-mode",
                        "task_aware",
                        "--projection-dim",
                        "64",
                        "--task-rank",
                        "64",
                        "--scene-shrinkage",
                        str(shrinkage),
                    ],
                )
            )
    return jobs


SUITES = {
    "budget": budget_jobs,
    "byte_match": byte_match_jobs,
    "components": component_jobs,
    "shuffled_labels": shuffled_label_jobs,
    "random_seeds": random_seed_jobs,
    "structured_baseline": structured_baseline_jobs,
    "coverage": coverage_jobs,
    "clients": client_jobs,
    "participation": participation_jobs,
    "rank": rank_jobs,
    "sensitivity": sensitivity_jobs,
}


def valid_output(job: Job) -> bool:
    if not job.output.exists() or job.output.stat().st_size < 500:
        return False
    try:
        result = json.loads(job.output.read_text(encoding="utf-8"))
        valid = np_is_finite(result["results"]["fedscore"])
        if job.scores_output is not None:
            valid = valid and job.scores_output.exists()
        return valid
    except (KeyError, ValueError, json.JSONDecodeError):
        return False


def np_is_finite(value: object) -> bool:
    try:
        number = float(value)
        return number == number and abs(number) != float("inf")
    except (TypeError, ValueError):
        return False


def run_job(job: Job, runner: Path, timeout: int) -> dict[str, object]:
    job.output.parent.mkdir(parents=True, exist_ok=True)
    if job.scores_output is not None:
        job.scores_output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    process = subprocess.run(
        [sys.executable, str(runner), *job.arguments],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "name": job.name,
        "suite": job.suite,
        "output": str(job.output.resolve()),
        "returncode": process.returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "stdout_tail": process.stdout[-1000:],
        "stderr_tail": process.stderr[-3000:],
    }


def write_status(status: dict[str, object], *paths: Path) -> None:
    rendered = json.dumps(status, indent=2) + "\n"
    for path in paths:
        path.write_text(rendered, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/ccfb_full"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.output_root.resolve()
    selected = list(SUITES) if args.suite == "all" else [args.suite]
    jobs = [job for suite in selected for job in SUITES[suite](root)]
    pending = [job for job in jobs if not valid_output(job)]
    status_path = root / f"run_status_{args.suite}.json"
    live_status_path = root / "run_status.json"
    status = {
        "started_at": datetime.now().isoformat(),
        "selected_suites": selected,
        "total_jobs": len(jobs),
        "skipped_valid": len(jobs) - len(pending),
        "pending": len(pending),
        "completed": 0,
        "failed": 0,
        "records": [],
    }
    root.mkdir(parents=True, exist_ok=True)
    write_status(status, status_path, live_status_path)
    print(json.dumps({key: status[key] for key in status if key != "records"}))
    if args.dry_run:
        return
    runner = Path(__file__).with_name("run_fedscore.py")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_job, job, runner, args.timeout): job for job in pending
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                record = future.result()
            except Exception as error:  # preserve the matrix and continue
                record = {
                    "name": job.name,
                    "suite": job.suite,
                    "output": str(job.output.resolve()),
                    "returncode": -1,
                    "elapsed_seconds": 0.0,
                    "stderr_tail": repr(error),
                }
            status["records"].append(record)
            if record["returncode"] == 0 and valid_output(job):
                status["completed"] += 1
            else:
                status["failed"] += 1
            status["remaining"] = len(pending) - status["completed"] - status["failed"]
            status["updated_at"] = datetime.now().isoformat()
            write_status(status, status_path, live_status_path)
            print(
                f"[{status['completed'] + status['failed']}/{len(pending)}] "
                f"{job.name} rc={record['returncode']} "
                f"{record['elapsed_seconds']:.1f}s",
                flush=True,
            )
    status["finished_at"] = datetime.now().isoformat()
    write_status(status, status_path, live_status_path)
    if status["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
