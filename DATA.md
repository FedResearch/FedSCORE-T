# Data preparation

| Benchmark | Train / evaluation | Rows | Label construction and order | Source |
|---|---|---:|---|---|
| PASCAL VOC2012 | train / val | 5,717 / 5,823 | Read the published split list in order. Mark each object class present in the XML, including difficult objects. | [PASCAL VOC](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/) |
| PASCAL VOC2007 | trainval / test | 5,011 / 4,952 | Same 20 VOC classes and XML conversion as VOC2012. | [PASCAL VOC](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/) |
| MS-COCO 2017 | train2017 / val2017 | 118,287 / 5,000 | Sort images and the 80 categories by numeric ID. Mark annotated categories present, including crowd annotations. Keep images with no positive labels. | [COCO downloads](https://cocodataset.org/#download) |
| NUS-WIDE TC21 | database / test (query) | 193,734 / 2,100 | Keep file order and the 21 columns of the published one-hot matrices. | [TC21 distribution](https://www.kaggle.com/datasets/xinleili/nuswide) |

Each split CSV in [manifests](manifests/) lists the zero-based cache row, image identifier and filename. The TC21 database contains 193,729 distinct numeric image IDs. Five IDs occur twice within the database. All 2,100 query IDs are distinct and disjoint from database IDs. The separate nearest-neighbour CSV records feature similarity for the near-duplicate sensitivity analysis. Three query images have a nearest training cosine above 0.99. The primary evaluation uses all 2,100 queries. Source-list, historical cache and manifest SHA-256 values, label counts and overlap checks are in [audit.json](manifests/audit.json).

## Extract frozen features

Install the optional image dependencies and obtain the OpenAI RN50 checkpoint. The reference checkpoint SHA-256 is `afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762`. [OpenAI CLIP checkpoint registry](https://github.com/openai/CLIP/blob/main/clip/clip.py)

```sh
python -m pip install -e ".[features]"
python scripts/extract_features.py --dataset voc2012 --root data/raw/voc2012/VOCdevkit/VOC2012 --split train --checkpoint data/RN50.pt --output data/features/voc2012_train_rn50.npz
python scripts/extract_features.py --dataset voc2012 --root data/raw/voc2012/VOCdevkit/VOC2012 --split val --checkpoint data/RN50.pt --output data/features/voc2012_val_rn50.npz
```

Use `--device cpu` for CPU extraction. OpenCLIP supplies the checkpoint-specific evaluation transform. Each image is converted to RGB and encoded to a unit-length feature. Each class uses four text templates. The extractor normalizes individual text embeddings, averages them, renormalizes the class vector and computes scaled image–text similarities. The code stores float32 `features[N,D]`, `targets[N,K]`, `logits[N,K]`, ordered `class_names` and image filenames in `paths`. RN50 has 1,024 feature dimensions. The ViT-B/32 transfer experiment has 512. Archive hashes identify the historical files. Rebuilt NPZ files can differ at the byte level due to stored paths, compression or numerical precision.

Use the following inputs with the same extractor. For each row, run once per split and use the specified output stem followed by `_rn50.npz` under `data/features/`.

| Dataset | Split | `--root` relative to `data/raw/` | Additional input | Output stem |
|---|---|---|---|---|
| voc2007 | trainval / test | `voc2007/VOCtrainval_06-Nov-2007/VOCdevkit/VOC2007` or `voc2007/VOCtest_06-Nov-2007/VOCdevkit/VOC2007` | — | `voc2007_trainval` / `voc2007_test` |
| coco2017 | train2017 / val2017 | `coco2017/train2017` or `coco2017/val2017` | `--annotation-file data/raw/coco2017/annotations/instances_train2017.json` or the corresponding `instances_val2017.json` | `coco2017_train` / `coco2017_val` |
| nuswide | database / test | `nuswide/kaggle_tc21/NUS-WIDE` (contains image lists, one-hot files and the images directory) | — | `nuswide_database` / `nuswide_test` |

### NUS-WIDE prompt alignment

The target column names were identified by exact agreement with the original 81-concept training annotations on all 193,734 database rows. The published mapping, four templates and reference zero-shot results are in [tc21_prompts.json](manifests/tc21_prompts.json). The raw-image extractor uses this verified order. For a historical RN50 archive, the conversion utility reorders 19 existing scores by concept and computes the two missing columns, flowers and tree, from the stored features. Run it on the database and test archives separately before calibration.

To verify the semantic mapping independently, use the original NUS-WIDE image list and ground-truth label vectors.

```sh
python -m scripts.verify_tc21_labels --tc21 data/raw/nuswide/kaggle_tc21/NUS-WIDE --imagelist data/raw/nuswide/standard81/sources/Imagelist.txt --all-labels data/raw/nuswide/standard81/metadata/Groundtruth/AllLabels
```

To convert legacy archives, run the following commands.

```sh
python scripts/align_tc21_cache.py --input legacy/nuswide_database_rn50.npz --checkpoint data/RN50.pt --output data/features/nuswide_database_rn50.npz
python scripts/align_tc21_cache.py --input legacy/nuswide_test_rn50.npz --checkpoint data/RN50.pt --output data/features/nuswide_test_rn50.npz
```

### Validate your inputs

After building all eight caches, compare them with the public source lists. The audit writes regenerated manifests, per-label counts, overlap checks and cosine nearest neighbours under `outputs/split_audit/`. Running `python -m scripts.verify_release` separately checks the distributed records against the reference digests. The tested environment used Python 3.10.19, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.7.2, PyTorch 2.7.1, threadpoolctl 3.6.0 and open_clip_torch 3.2.0.

```sh
python scripts/audit_comnet_splits.py --raw data/raw --feature-root data/features --out outputs/split_audit
```
