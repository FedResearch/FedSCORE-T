"""Identify TC21 column semantics using only the retrieval database annotations."""

import argparse
from pathlib import Path

import numpy as np

from fedh_bcp.datasets import NUSWIDE_TC21_CLASSES


def basename(value):
    return value.strip().replace(chr(92), "/").rsplit("/", 1)[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tc21", required=True, type=Path, help="TC21 directory with database_img.txt")
    parser.add_argument("--imagelist", required=True, type=Path, help="Original 81-concept Imagelist.txt")
    parser.add_argument("--all-labels", required=True, type=Path, help="Directory with Labels_*.txt")
    args = parser.parse_args()
    names = [basename(s) for s in args.imagelist.read_text().splitlines() if s.strip()]
    lookup = {name: i for i, name in enumerate(names)}
    if len(lookup) != len(names):
        raise ValueError("Ambiguous filename in original image list")
    database = (args.tc21 / "database_img.txt").read_text().splitlines()
    ids = [lookup[basename(s)] for s in database if s.strip()]
    targets = np.loadtxt(args.tc21 / "database_label_onehot.txt", dtype=np.int8)
    if targets.shape != (len(ids), 21):
        raise ValueError("TC21 database image and label dimensions differ")
    matches = [[] for _ in range(21)]
    for path in sorted(args.all_labels.glob("Labels_*.txt")):
        labels = np.fromfile(path, dtype=np.int8, sep=" ")
        if len(labels) != len(names):
            raise ValueError(f"Source row count differs for {path.name}")
        for col in np.flatnonzero((labels[ids, None] == targets).all(axis=0)):
            matches[col].append(path.stem.removeprefix("Labels_"))
    if matches != [[name] for name in NUSWIDE_TC21_CLASSES]:
        raise ValueError(f"Expected one exact training match per target column, found {matches}")
    print(f"Verified all 21 concepts on {len(ids)} database rows.")


if __name__ == "__main__":
    main()
