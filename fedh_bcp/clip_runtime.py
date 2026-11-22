from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .datasets import ImageRecord
from .io import FeatureArchive


PROMPT_TEMPLATES = (
    "a photo of a {}.",
    "a photo of the {}.",
    "a blurry photo of a {}.",
    "a close-up photo of a {}.",
)


def _open_clip():
    try:
        import open_clip
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("open_clip is required for feature extraction") from exc
    return open_clip


def _create_model_and_preprocess(open_clip, model_name: str, checkpoint: str | Path, device: str):
    """Load either an OpenCLIP state dict or the legacy OpenAI TorchScript file."""

    checkpoint = str(checkpoint)
    try:
        scripted = torch.jit.load(checkpoint, map_location="cpu")
    except RuntimeError:
        return open_clip.create_model_and_transforms(
            model_name, pretrained=checkpoint, device=device
        )[:3:2]
    root_logger = logging.getLogger()
    previous_level = root_logger.level
    try:
        root_logger.setLevel(logging.ERROR)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=None, device="cpu"
        )
    finally:
        root_logger.setLevel(previous_level)
    state = scripted.state_dict()
    # OpenAI archives carry three scalar metadata buffers not present in
    # current OpenCLIP models. All learned parameters must still match.
    incompatible = model.load_state_dict(state, strict=False)
    unexpected = set(incompatible.unexpected_keys) - {"input_resolution", "context_length", "vocab_size"}
    if incompatible.missing_keys or unexpected:
        raise RuntimeError(
            f"checkpoint/model mismatch; missing={incompatible.missing_keys}, unexpected={sorted(unexpected)}"
        )
    return model.to(device), preprocess


@torch.inference_mode()
def extract_open_clip_archive(
    records: Sequence[ImageRecord],
    class_names: Sequence[str],
    model_name: str,
    checkpoint: str | Path,
    device: str = "cuda",
    batch_size: int = 32,
    limit: int | None = None,
    start: int = 0,
) -> FeatureArchive:
    open_clip = _open_clip()
    model, preprocess = _create_model_and_preprocess(open_clip, model_name, checkpoint, device)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    text_features = []
    for class_name in class_names:
        prompts = tokenizer([template.format(class_name.replace("_", " ")) for template in PROMPT_TEMPLATES]).to(device)
        encoded = model.encode_text(prompts, normalize=True)
        averaged = encoded.mean(dim=0)
        text_features.append(averaged / averaged.norm())
    text_features_t = torch.stack(text_features)
    if start < 0:
        raise ValueError("feature extraction start must be non-negative")
    stop = None if limit is None else start + limit
    selected = list(records[start:stop])
    logits_batches, feature_batches, targets, paths = [], [], [], []
    for start in range(0, len(selected), batch_size):
        batch = selected[start : start + batch_size]
        images = torch.stack([preprocess(Image.open(item.path).convert("RGB")) for item in batch]).to(device)
        features = model.encode_image(images, normalize=True)
        scale = model.logit_scale.exp().clamp(max=100.0)
        logits = scale * features @ text_features_t.T
        logits_batches.append(logits.float().cpu().numpy())
        feature_batches.append(features.float().cpu().numpy())
        targets.extend(item.target for item in batch)
        paths.extend(item.path.name for item in batch)
    return FeatureArchive(
        logits=np.concatenate(logits_batches),
        features=np.concatenate(feature_batches),
        targets=np.asarray(targets, dtype=np.float32),
        class_names=np.asarray(class_names),
        paths=np.asarray(paths),
    )
