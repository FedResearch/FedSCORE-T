"""Run the random or two-round task-aware FedSCORE covariance adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fedh_bcp.sketch import SketchConfig, run_fedscore
from fedh_bcp.datasets import check_prompt_order


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--projection-dim", type=int, default=256)
    parser.add_argument(
        "--projection-mode",
        choices=("random", "task_aware", "cca"),
        default="random",
    )
    parser.add_argument("--task-rank", type=int, default=64)
    parser.add_argument("--projection-seed", type=int, default=2606)
    parser.add_argument(
        "--cca-feature-ridge",
        type=float,
        default=0.1,
        help="Scale-relative feature covariance ridge for projection-mode=cca.",
    )
    parser.add_argument(
        "--cca-label-ridge",
        type=float,
        default=0.1,
        help="Scale-relative label covariance ridge for projection-mode=cca.",
    )
    parser.add_argument(
        "--projection-label-mode",
        choices=("true", "shuffled"),
        default="true",
        help="Labels used only to construct the task-aware projection.",
    )
    parser.add_argument("--num-clients", type=int, default=8)
    parser.add_argument("--num-regimes", type=int, default=4)
    parser.add_argument("--stage-offsets", nargs="+", type=int, default=[0, 1, 2, 0])
    parser.add_argument("--client-fraction", type=float, default=1.0)
    parser.add_argument("--calibration-fraction", type=float, default=0.1)
    parser.add_argument("--scene-temperature", type=float, default=0.02)
    parser.add_argument("--scene-shrinkage", type=float, default=1000.0)
    parser.add_argument("--calibration-tolerance", type=float, default=0.001)
    parser.add_argument("--ridge-candidates", nargs="+", type=float)
    parser.add_argument("--scene-scales", nargs="+", type=float)
    parser.add_argument("--clip-scales", nargs="+", type=float)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-clip-fusion", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    train = np.load(args.train, allow_pickle=False)
    validation = np.load(args.validation, allow_pickle=False)
    if not args.no_clip_fusion:
        check_prompt_order(train)
        check_prompt_order(validation)
    train_targets = train["targets"] if "targets" in train else train["labels"]
    val_targets = (
        validation["targets"] if "targets" in validation else validation["labels"]
    )
    use_logits = (
        not args.no_clip_fusion
        and "logits" in train
        and "logits" in validation
    )
    result = run_fedscore(
        train["features"],
        train_targets,
        validation["features"],
        val_targets,
        train["logits"] if use_logits else None,
        validation["logits"] if use_logits else None,
        SketchConfig(
            num_clients=args.num_clients,
            num_regimes=args.num_regimes,
            stage_offsets=tuple(args.stage_offsets),
            calibration_fraction=args.calibration_fraction,
            client_fraction=args.client_fraction,
            projection_dim=args.projection_dim,
            projection_mode=args.projection_mode,
            projection_label_mode=args.projection_label_mode,
            task_rank=args.task_rank,
            projection_seed=args.projection_seed,
            cca_feature_ridge=args.cca_feature_ridge,
            cca_label_ridge=args.cca_label_ridge,
            scene_scale_candidates=(
                tuple(args.scene_scales)
                if args.scene_scales is not None
                else SketchConfig.scene_scale_candidates
            ),
            clip_scale_candidates=(
                tuple(args.clip_scales)
                if args.clip_scales is not None
                else SketchConfig.clip_scale_candidates
            ),
            ridge_candidates=(
                tuple(args.ridge_candidates)
                if args.ridge_candidates is not None
                else SketchConfig.ridge_candidates
            ),
            scene_temperature=args.scene_temperature,
            scene_shrinkage=args.scene_shrinkage,
            calibration_tolerance=args.calibration_tolerance,
            seed=args.seed,
        ),
        return_prediction_scores=args.scores_output is not None,
    )
    result["source"] = {
        "train": str(args.train.resolve()),
        "validation": str(args.validation.resolve()),
    }
    if args.scores_output is not None:
        scores = result.pop("prediction_scores")
        regimes = result.pop("validation_regimes")
        args.scores_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.scores_output,
            scores=scores,
            targets=val_targets,
            regimes=regimes,
        )
        result["source"]["scores_output"] = str(args.scores_output.resolve())
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    if not args.quiet:
        print(rendered)


if __name__ == "__main__":
    main()
