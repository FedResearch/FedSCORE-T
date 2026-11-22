"""Check actual cache rows against source lists and export portable image IDs."""

import argparse
import csv
import hashlib
import json
import mmap
from pathlib import Path
import re
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_matrix import DATASETS


# SHA-256 of the four public Kaggle files, after decompressing the download.
TC21_URL = "https://www.kaggle.com/datasets/xinleili/nuswide"
TC21_DIGESTS = {
    "database_img.txt":"9b9024c97341abc2d02c181af6ea344b2f5036c5e24903acf9ec4519265ab7e6",
    "database_label_onehot.txt":"bacbd4414e9929c11923b43a0f823037c1c9380e7d1af3f5697ca9908ad4e81b",
    "test_img.txt":"a1966774165da8db56c05b0ea4f8f2353ea20fe0225d7414573ce43ee3080ba6",
    "test_label_onehot.txt":"5c5ed44f68635ffc3797663dc2c3af7fc956ce4f19b9651ea0cee15396a4b5f3",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--feature-root",type=Path,help="Locate the original NPZ files below this directory.")
    parser.add_argument("--out", type=Path, default=Path("outputs/comnet_revision/splits"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    split_names = {"voc2012": ("train","val"), "voc2007": ("trainval","test"),
                   "coco2017": ("train2017","val2017"), "nuswide": ("database","test")}
    report = {}
    for ds, (train, ev, _) in DATASETS.items():
        keys, filenames, details = [], [], {}
        for source, split in zip((train, ev), split_names[ds]):
            if args.feature_root:
                matches=list(args.feature_root.rglob(source.name))
                if len(matches)!=1:
                    raise ValueError(f"Expected one cache named {source.name}, found {len(matches)}")
                source=matches[0]
            if split == split_names[ds][0]:
                train_source = source
            else:
                eval_source = source
            with np.load(source, allow_pickle=False) as data:
                files = [str(p).replace(chr(92), "/").rsplit("/", 1)[-1] for p in data["paths"]]
                labels = data["targets"]
            stems = [Path(f).stem for f in files]
            ids = [re.fullmatch(r"\d+_(\d+)", s)[1] for s in stems] if ds == "nuswide" else stems
            record = dict(rows=len(ids),unique_image_ids=len(set(ids)),
                          unique_filenames=len(set(files)),archive_name=source.name,
                          cache_sha256=digest(source),positive_rows_per_label=labels.sum(0).astype(int).tolist())
            if ds == "nuswide":
                base = args.raw/ds/"kaggle_tc21"/"NUS-WIDE"
                path = base/f"{split}_img.txt"
                ref = [s.replace(chr(92), "/").rsplit("/", 1)[-1] for s in path.read_text().splitlines() if s.strip()]
                lab = base/f"{split}_label_onehot.txt"
                record["source_labels_equal"] = bool(np.array_equal(labels, np.loadtxt(lab, dtype=np.float32)))
                record["source_label_sha256"] = digest(lab)
            elif ds.startswith("voc"):
                base = args.raw/ds
                if ds == "voc2007":
                    base = base/f"VOC{split}_06-Nov-2007"
                path = base/"VOCdevkit"/ds.upper()/"ImageSets"/"Main"/f"{split}.txt"
                ref = [s.strip()+".jpg" for s in path.read_text().splitlines() if s.strip()]
            else:
                path = args.raw/ds/"annotations"/f"instances_{split}.json"
                # The original instances files store images before annotations.
                # Decode just the images array to avoid loading all polygons.
                with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
                    start = re.search(rb'"images"\s*:\s*', raw).end()
                    stop = re.compile(rb'\],\s*"(annotations|categories)"\s*:').search(raw, start).start()+1
                    imgs = json.loads(raw[start:stop])
                ref = [img["file_name"] for img in sorted(imgs,key=lambda img:img["id"])]
            record.update(source_file=path.name, source_sha256=digest(path), source_order_equal=files==ref)
            if ds=="nuswide":
                record["published_distribution"]=TC21_URL
                record["matches_public_hashes"]=(record["source_sha256"]==TC21_DIGESTS[path.name]
                                                 and record["source_label_sha256"]==TC21_DIGESTS[lab.name])
                if not record["matches_public_hashes"]:
                    raise ValueError("TC21 source files differ from the pinned public distribution")
            if files != ref or record.get("source_labels_equal") is False:
                raise ValueError(f"cache/source disagreement in {ds}/{split}")
            manifest = args.out/f"{ds}_{split}.csv"
            with manifest.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(("cache_row_0based","image_id","filename"))
                w.writerows((i,id_,name) for i,(id_,name) in enumerate(zip(ids,files)))
            record["manifest_sha256"] = digest(manifest)
            keys.append(ids)
            filenames.append(files)
            details[split] = record
        details["shared_filenames"] = len(set(filenames[0]) & set(filenames[1]))
        details["shared_ids"] = sorted(set(keys[0]) & set(keys[1]))
        if ds == "nuswide":
            with np.load(eval_source) as a, np.load(train_source) as b:
                q, x = a["features"], b["features"]
            q /= np.linalg.norm(q,axis=1,keepdims=True)
            best, bestidx = np.full(len(q),-np.inf), np.full(len(q),-1)
            hits = 0
            with threadpool_limits(limits=2):
                for start in range(0,len(x),2048):
                    block = x[start:start+2048]
                    sim = q @ (block / np.linalg.norm(block,axis=1,keepdims=True)).T
                    hits += int((sim > 0.99).sum())
                    nearest = sim.argmax(1)
                    values = sim[np.arange(len(q)),nearest]
                    improve = values > best
                    best[improve], bestidx[improve] = values[improve], start+nearest[improve]
            details.update(cosine_threshold=0.99, above_threshold_pairs=hits,
                           queries_above_threshold=int((best>0.99).sum()), max_cosine=float(best.max()))
            with (args.out/"nuswide_query_nearest.csv").open("w",newline="",encoding="utf-8") as f:
                w=csv.writer(f)
                w.writerow(("query_id","nearest_database_id","rn50_cosine"))
                w.writerows((keys[1][i],keys[0][j],s) for i,(j,s) in enumerate(zip(bestidx,best)))
        report[ds]=details
        print(ds,[(s,details[s]["rows"]) for s in split_names[ds]],"overlap",len(details["shared_ids"]),flush=True)
        (args.out/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
