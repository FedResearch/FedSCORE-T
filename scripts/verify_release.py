"""Check the published split manifests, payload ledger and paired comparison tables."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from scripts.comnet_traffic import matched, traffic
from scripts.run_matrix import DATASETS, SEEDS


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def verify_splits():
    folder = ROOT / "manifests"
    audits = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    for name in DATASETS:
        splits = []
        for split, record in audits[name].items():
            if not isinstance(record, dict) or "manifest_sha256" not in record:
                continue
            path = folder / f"{name}_{split}.csv"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != record["manifest_sha256"]:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
            ids = []
            for i, sample in enumerate(rows(path)):
                if int(sample["cache_row_0based"]) != i:
                    raise ValueError(f"Unexpected row index in {path.name}")
                ids.append(sample["image_id"])
            np.testing.assert_equal((len(ids), len(set(ids))), (record["rows"], record["unique_image_ids"]))
            splits.append(set(ids))
        if len(splits) != 2 or sorted(splits[0] & splits[1]) != audits[name]["shared_ids"]:
            raise ValueError(f"Split overlap disagrees with audit for {name}")


def verify_traffic():
    ledger = {}
    for row in rows(RESULTS / "payload_ledger.csv"):
        key = tuple(row[k] for k in ("dataset", "scenario", "downlink", "projection", "method", "direction", "message"))
        if key in ledger:
            raise ValueError(f"Duplicate payload entry {key}")
        ledger[key] = (int(row["dimension"]), int(row["bytes"]))
    expected = {}
    for ds, (_, _, k) in DATASETS.items():
        for scenario in ("S1", "S2", "S3"):
            for link in ("unicast", "broadcast"):
                for projection in ("basis", "full"):
                    for method, d in (("task", 64), ("random", matched(k, scenario, link, projection))):
                        _, _, uploads, downloads = traffic(k, d, method == "task", scenario, link, projection)
                        for direction, messages in (("up", uploads), ("down", downloads)):
                            for message, count in messages.items():
                                expected[ds, scenario, link, projection, method, direction, message] = (d, count)
    if ledger != expected:
        raise ValueError("Per-message dimensions or bytes differ from the communication model")
    return len(ledger)


def holm(p_values):
    p = np.asarray(p_values)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def verify_results():
    runs = defaultdict(list)
    for row in rows(RESULTS / "paired_by_seed.csv"):
        runs[row["comparison"], row["dataset"], int(row["task_dim"])].append(row)
    count = 0
    for comparison, file, family_size in (("same_dimension", "same_dimension.csv", 16),
                                          ("uplink", "uplink.csv", 8), ("s2", "s2_prompt_aligned.csv", 16)):
        p_values, published, primary, primary_p = [], [], [], []
        for row in rows(RESULTS / file):
            d, ds = int(row["d"]), row["dataset"]
            pairs = sorted(runs.pop((comparison, ds, d)), key=lambda x: int(x["seed"]))
            np.testing.assert_equal([int(x["seed"]) for x in pairs], list(SEEDS))
            rd = int(row.get("random_d", d))
            if any(int(x["random_dim"]) != rd for x in pairs):
                raise ValueError(f"Wrong control dimension in {file} for {ds}/{d}")
            a, b = (np.array([float(x[col]) for x in pairs]) for col in ("task_map_pct", "random_map_pct"))
            diff = a - b
            mean = diff.mean()
            half = stats.t.ppf(.975, len(diff) - 1) * stats.sem(diff)
            p = stats.ttest_1samp(diff, 0).pvalue
            columns = ("task_map", "random_map", "mean", "low", "high", "p_raw") if comparison == "s2" else (
                "task", "control", "gain", "low", "high", "p")
            np.testing.assert_allclose([a.mean(), b.mean(), mean, mean-half, mean+half, p],
                                       [float(row[c]) for c in columns], atol=1e-8, rtol=1e-7)
            if comparison == "s2":
                k = DATASETS[ds][2]
                np.testing.assert_equal(rd, matched(k, "S2", "unicast", "basis", d))
                for width, task, key in ((d, True, "task_bytes"), (rd, False, "random_bytes")):
                    total = sum(traffic(k, width, task, "S2", "unicast", "basis")[:2])
                    np.testing.assert_equal(total, int(row[key]))
                if d == 64:
                    primary.append(p)
                    primary_p.append(float(row["holm_primary_four"]))
            p_values.append(p)
            published.append(float(row["holm_16" if comparison == "s2" else "holm"]))
            count += len(pairs)
        np.testing.assert_equal(len(p_values), family_size)
        np.testing.assert_allclose(holm(p_values), published, atol=1e-8)
        if comparison == "s2":
            np.testing.assert_equal(len(primary), 4)
            np.testing.assert_allclose(holm(primary), primary_p, atol=1e-8)
    if runs:
        raise ValueError("Unexpected comparisons in the per-seed file")
    return count


if __name__ == "__main__":
    verify_splits()
    messages = verify_traffic()
    pairs = verify_results()
    print(f"Verified 8 split manifests, {messages} payload entries and {pairs} seed pairs.")
