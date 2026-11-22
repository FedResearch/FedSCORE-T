"""Resumable FedSCORE-T cross-backbone runs on frozen CLIP ViT-B/32."""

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


SEEDS = (7, 17, 27, 37, 47)
DATASETS = {
    "voc2012": (
        Path("outputs/backbone_vitb32/features/voc2012_train_vitb32.npz"),
        Path("outputs/backbone_vitb32/features/voc2012_val_vitb32.npz"),
    ),
    "coco2017": (
        Path("outputs/backbone_vitb32/features/coco2017_train_vitb32.npz"),
        Path("outputs/backbone_vitb32/features/coco2017_val_vitb32.npz"),
    ),
}


@dataclass(frozen=True)
class Job:
    name: str
    arguments: tuple[str, ...]
    output: Path


def jobs(root: Path, datasets: list[str]) -> list[Job]:
    result = []
    for dataset in datasets:
        train, validation = DATASETS[dataset]
        for mode in ("random", "task_aware"):
            for seed in SEEDS:
                output = root / "runs" / f"{dataset}_{mode}_d64_s{seed}.json"
                arguments = (
                    "--train",
                    str(train.resolve()),
                    "--validation",
                    str(validation.resolve()),
                    "--projection-mode",
                    mode,
                    "--projection-label-mode",
                    "true",
                    "--projection-dim",
                    "64",
                    "--task-rank",
                    "64",
                    "--seed",
                    str(seed),
                    "--quiet",
                    "--output",
                    str(output.resolve()),
                )
                result.append(Job(f"{dataset}/{mode}/s{seed}", arguments, output))
    return result


def valid_output(job: Job) -> bool:
    if not job.output.exists() or job.output.stat().st_size < 500:
        return False
    try:
        payload = json.loads(job.output.read_text(encoding="utf-8"))
        score = float(payload["results"]["fedscore"])
        return score == score and payload["config"]["projection_dim"] == 64
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def run_job(job: Job, runner: Path, timeout: int) -> dict[str, object]:
    job.output.parent.mkdir(parents=True, exist_ok=True)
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
        "output": str(job.output.resolve()),
        "returncode": process.returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "stdout_tail": process.stdout[-1000:],
        "stderr_tail": process.stderr[-3000:],
    }


def write_status(status: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("voc2012", "coco2017", "all"), default="all"
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/backbone_vitb32")
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    missing = [
        str(path.resolve())
        for dataset in selected
        for path in DATASETS[dataset]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(f"missing feature archives: {missing}")
    matrix = jobs(args.output_root.resolve(), selected)
    pending = [job for job in matrix if not valid_output(job)]
    status_path = args.output_root.resolve() / f"run_status_{args.dataset}.json"
    status = {
        "started_at": datetime.now().isoformat(),
        "backbone": "OpenAI CLIP ViT-B/32",
        "datasets": selected,
        "total_jobs": len(matrix),
        "skipped_valid": len(matrix) - len(pending),
        "pending": len(pending),
        "completed": 0,
        "failed": 0,
        "records": [],
    }
    write_status(status, status_path)
    print(json.dumps({key: value for key, value in status.items() if key != "records"}))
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
            except Exception as error:
                record = {
                    "name": job.name,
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
            status["remaining"] = (
                len(pending) - status["completed"] - status["failed"]
            )
            status["updated_at"] = datetime.now().isoformat()
            write_status(status, status_path)
            print(
                f"[{status['completed'] + status['failed']}/{len(pending)}] "
                f"{job.name} rc={record['returncode']} "
                f"{record['elapsed_seconds']:.1f}s",
                flush=True,
            )
    status["finished_at"] = datetime.now().isoformat()
    write_status(status, status_path)
    if status["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
