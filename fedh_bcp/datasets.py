from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)

# Semantic order of the public TC21 one-hot columns, verified on database rows.
NUSWIDE_TC21_CLASSES = ('sky', 'clouds', 'person', 'water', 'animal', 'grass', 'buildings', 'window', 'plants', 'lake', 'ocean', 'road', 'flowers', 'sunset', 'reflection', 'rocks', 'vehicle', 'snow', 'tree', 'beach', 'mountain')


@dataclass
class ImageRecord:
    path: Path
    target: np.ndarray


def check_prompt_order(archive):
    """Catch the historical TC21 cache before training with misaligned text scores."""
    if "class_names" in archive and "logits" in archive:
        names = tuple(str(n) for n in archive["class_names"])
        historical = (set(NUSWIDE_TC21_CLASSES) - {"flowers", "tree"}) | {"airport", "food"}
        if len(names) == 21 and set(names) == historical:
            raise ValueError("Legacy TC21 prompt order. Rebuild with scripts/extract_features.py "
                             "or convert the archive with scripts/align_tc21_cache.py.")


def load_voc(root: str | Path, split: str = "test") -> tuple[list[ImageRecord], list[str]]:
    root = Path(root)
    split_file = root / "ImageSets" / "Main" / f"{split}.txt"
    identifiers = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    lookup = {name: index for index, name in enumerate(VOC_CLASSES)}
    records = []
    for identifier in identifiers:
        target = np.zeros(len(VOC_CLASSES), dtype=np.float32)
        annotation = ET.parse(root / "Annotations" / f"{identifier}.xml").getroot()
        for object_node in annotation.findall("object"):
            name = object_node.findtext("name", default="").strip().lower()
            if name in lookup:
                target[lookup[name]] = 1.0
        records.append(ImageRecord(root / "JPEGImages" / f"{identifier}.jpg", target))
    return records, list(VOC_CLASSES)


def load_coco(
    image_root: str | Path, annotation_file: str | Path
) -> tuple[list[ImageRecord], list[str]]:
    image_root = Path(image_root)
    payload = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    categories = sorted(payload["categories"], key=lambda item: item["id"])
    class_names = [item["name"] for item in categories]
    category_lookup = {item["id"]: index for index, item in enumerate(categories)}
    images = {item["id"]: item for item in payload["images"]}
    targets = {image_id: np.zeros(len(categories), dtype=np.float32) for image_id in images}
    for annotation in payload["annotations"]:
        image_id = annotation["image_id"]
        category_id = annotation["category_id"]
        if image_id in targets and category_id in category_lookup:
            targets[image_id][category_lookup[category_id]] = 1.0
    records = [
        ImageRecord(image_root / image["file_name"], targets[image_id])
        for image_id, image in sorted(images.items())
    ]
    return records, class_names


def load_nuswide_tc21(
    root: str | Path, split: str = "database"
) -> tuple[list[ImageRecord], list[str]]:
    """Load the standard NUS-WIDE 21-concept retrieval database/query files."""

    root = Path(root)
    aliases = {"train": "database", "val": "test", "query": "test"}
    split = aliases.get(split, split)
    if split not in {"database", "test"}:
        raise ValueError("NUS-WIDE split must be database/train or test/query")
    image_file = root / f"{split}_img.txt"
    label_file = root / f"{split}_label_onehot.txt"
    relative_paths = [
        line.strip().replace("\\", "/")
        for line in image_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    targets = np.loadtxt(label_file, dtype=np.float32)
    if targets.ndim == 1:
        targets = targets[None, :]
    if len(relative_paths) != len(targets):
        raise ValueError("NUS-WIDE image and label counts differ")
    if targets.shape[1] != len(NUSWIDE_TC21_CLASSES):
        raise ValueError("expected the 21-concept NUS-WIDE label matrix")
    records = [
        ImageRecord(root / relative_path, target)
        for relative_path, target in zip(relative_paths, targets)
    ]
    missing = [str(record.path) for record in records if not record.path.exists()]
    if missing:
        raise FileNotFoundError(f"NUS-WIDE is missing {len(missing)} images; first={missing[0]}")
    return records, list(NUSWIDE_TC21_CLASSES)


def load_named_dataset(
    dataset: str,
    root: str | Path,
    annotation_file: str | Path | None = None,
    split: str = "test",
) -> tuple[list[ImageRecord], list[str]]:
    if dataset in {"voc2007", "voc2012"}:
        return load_voc(root, split)
    if dataset in {"coco2017"}:
        if annotation_file is None:
            raise ValueError("COCO requires --annotation-file")
        return load_coco(root, annotation_file)
    if dataset == "nuswide":
        return load_nuswide_tc21(root, split)
    raise ValueError("dataset must be voc2007, voc2012, coco2017, or nuswide")
