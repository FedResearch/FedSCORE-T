from __future__ import annotations

import argparse
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedh_bcp.clip_runtime import extract_open_clip_archive
from fedh_bcp.datasets import load_named_dataset
from fedh_bcp.io import save_feature_archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen OpenCLIP logits/features in benchmark order")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["voc2007", "voc2012", "coco2017", "nuswide"],
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--annotation-file", type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--model", default="RN50")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, class_names = load_named_dataset(args.dataset, args.root, args.annotation_file, args.split)
    archive = extract_open_clip_archive(
        records,
        class_names,
        args.model,
        args.checkpoint,
        args.device,
        args.batch_size,
        args.limit,
        args.start,
    )
    save_feature_archive(args.output, archive)
    print(f"saved {len(archive.logits)} samples to {args.output}")


if __name__ == "__main__":
    main()
