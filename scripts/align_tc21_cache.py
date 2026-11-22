"""Rebuild the text columns of one original RN50 TC21 archive in target order."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedh_bcp.clip_runtime import PROMPT_TEMPLATES, _create_model_and_preprocess, _open_clip
from fedh_bcp.datasets import NUSWIDE_TC21_CLASSES


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output file for the aligned archive")
    audit = Path(__file__).resolve().parents[1] / "manifests/tc21_prompts.json"
    record = json.loads(audit.read_text(encoding="utf-8"))
    with np.load(args.input, allow_pickle=False) as archive:
        names = archive["class_names"].tolist()
        if names != record["cached_names"]:
            raise ValueError("Expected the label and logit layout of the historical TC21 archive")
        features, old, targets = (archive[k] for k in ("features", "logits", "targets"))
        paths = [str(s).replace(chr(92), "/").rsplit("/", 1)[-1] for s in archive["paths"]]
    clip = _open_clip()
    model, _ = _create_model_and_preprocess(clip, "RN50", args.checkpoint, args.device)
    model.eval()
    tokenizer = clip.get_tokenizer("RN50")
    missing = [name for name in NUSWIDE_TC21_CLASSES if name not in names]
    weights = []
    for name in missing + names:
        tokens = tokenizer([template.format(name) for template in PROMPT_TEMPLATES]).to(args.device)
        avg = model.encode_text(tokens, normalize=True).mean(0)
        weights.append(avg / avg.norm())
    weights = (torch.stack(weights) * model.logit_scale.exp().clamp(max=100)).cpu().numpy()
    scores = features @ weights.T
    error = float(np.abs(scores[:, len(missing):] - old).max())
    if error > .003:
        raise ValueError(f"Cached prompt reconstruction error {error:.5f} exceeds tolerance")
    logits = np.column_stack([old[:, names.index(n)] if n in names else scores[:, missing.index(n)]
                              for n in NUSWIDE_TC21_CLASSES])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, features=features, targets=targets, logits=logits,
                        paths=np.asarray(paths), class_names=np.asarray(NUSWIDE_TC21_CLASSES))
    print(f"Aligned {len(targets)} rows; cached prompt max error {error:.6g}")


if __name__ == "__main__":
    main()
