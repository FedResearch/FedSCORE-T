from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FeatureArchive:
    logits: np.ndarray
    features: np.ndarray
    targets: np.ndarray
    class_names: np.ndarray
    paths: np.ndarray | None = None
    scene_ids: np.ndarray | None = None


def load_feature_archive(path: str | Path) -> FeatureArchive:
    with np.load(path, allow_pickle=False) as data:
        required = {"logits", "features", "targets", "class_names"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"archive is missing fields: {sorted(missing)}")
        return FeatureArchive(
            logits=data["logits"],
            features=data["features"],
            targets=data["targets"],
            class_names=data["class_names"],
            paths=data["paths"] if "paths" in data.files else None,
            scene_ids=data["scene_ids"] if "scene_ids" in data.files else None,
        )


def save_feature_archive(path: str | Path, archive: FeatureArchive) -> None:
    values = {
        "logits": archive.logits,
        "features": archive.features,
        "targets": archive.targets,
        "class_names": archive.class_names,
    }
    if archive.paths is not None:
        values["paths"] = archive.paths
    if archive.scene_ids is not None:
        values["scene_ids"] = archive.scene_ids
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)
