# FedSCORE-T

FedSCORE-T fits a multi-label classifier on frozen CLIP image features. Clients first contribute feature–label cross-moments, which the server uses to choose a projection. They then contribute second-order statistics in that subspace. A public random projection provides the fixed-dimension and matched-communication controls.

## Verify the published results

Run from the repository root with Python 3.10 or later.

```sh
python -m pip install -e ".[dev]"
python -m pytest
python -m scripts.verify_release
```

The verifier runs without images or model weights. It checks eight row-ordered split manifests, recomputes all 608 message entries in the deployment ledger, and uses 200 paired seed observations to reconstruct 40 comparisons, their confidence intervals, and their Holm-adjusted p-values.

| RN50 benchmark | FedSCORE-T at 64 | Random-64 | Gain at fixed dimension | Gain at matched uplink | Gain at matched S2 unicast |
|---|---:|---:|---:|---:|---:|
| VOC2012 | 88.743 | 85.965 | +2.779 | +1.556 | +0.839 |
| VOC2007 | 89.250 | 86.785 | +2.465 | +1.360 | +1.076 |
| COCO2017 | 69.842 | 64.455 | +5.388 | −0.082 | −0.568 |
| NUS-WIDE TC21 | 77.306 | 73.145 | +4.161 | +1.047 | +0.545 |

Scores are mean mAP in percentage points across data-partition seeds 7, 17, 27, 37 and 47. Each gain subtracts the corresponding random control. The last two columns give the random method a larger sketch. The separate reference tables contain the matched widths and uncertainty. [Fixed dimension](results/same_dimension.csv) · [Matched uplink](results/uplink.csv) · [Matched deployment](results/s2_prompt_aligned.csv) · [Per-seed observations](results/paired_by_seed.csv)

### Reproduce the NUS-WIDE Diff. of minima in Table 11

For each NUS-WIDE TC21 seed, `scene0` through `scene3` give mAP on a 0–100 scale for the same four evaluation clusters for FedSCORE-T (`task`) and Random-64 (`random`). Table 11 averages each of the following quantities across the five seeds. [Per-seed cluster scores](results/nuswide_tc21_metrics_by_seed.csv)

- **Diff. of minima** takes each method’s lowest cluster mAP for the seed and subtracts the Random-64 minimum from the FedSCORE-T minimum. The two minima can occur in different clusters.
- **Min. paired gain** subtracts Random-64 mAP from FedSCORE-T mAP within each cluster, then takes the smallest of those four gains for the seed.

Run this Python snippet from the repository root. It uses only the standard library.

```python
import csv
from statistics import mean

seeds = (7, 17, 27, 37, 47)
scenes = ("scene0", "scene1", "scene2", "scene3")
scores = {}
with open("results/nuswide_tc21_metrics_by_seed.csv", encoding="utf-8", newline="") as source:
    for row in csv.DictReader(source):
        key = (int(row["seed"]), row["method"])
        scores[key] = [float(row[scene]) for scene in scenes]

diff_of_minima = []
min_paired_gains = []
for seed in seeds:
    task = scores[seed, "task"]
    random = scores[seed, "random"]
    diff_of_minima.append(min(task) - min(random))
    min_paired_gains.append(min(t - r for t, r in zip(task, random)))

print(f"Diff. of minima: {mean(diff_of_minima):+.3f} mAP points")
print(f"Min. paired gain: {mean(min_paired_gains):+.3f} mAP points")
```

Expected output for the NUS-WIDE row of Table 11

```text
Diff. of minima: +9.433 mAP points
Min. paired gain: +5.320 mAP points
```

## Build the data and rerun a comparison

The data guide lists download sources, split sizes, label order, checked hashes, extraction commands and the NUS-WIDE prompt correction. Obtain the benchmark images and checkpoint from their respective providers. [Data preparation](DATA.md)

After building the two VOC2012 caches, run the paired seed-7 comparison.

```sh
python scripts/run_fedscore.py --train data/features/voc2012_train_rn50.npz --validation data/features/voc2012_val_rn50.npz --projection-mode task_aware --projection-dim 64 --task-rank 64 --seed 7 --output outputs/voc2012_task_s7.json
python scripts/run_fedscore.py --train data/features/voc2012_train_rn50.npz --validation data/features/voc2012_val_rn50.npz --projection-mode random --projection-dim 64 --seed 7 --output outputs/voc2012_random_s7.json
```

With the reference caches, `100 * results.fedscore` is approximately **88.785** for FedSCORE-T and **86.025** for Random-64. The JSON also records the selected ridge and fusion weights, per-scene metrics, and statistics uplink. Use the dataset-specific training and evaluation archives in both commands to run a different benchmark.

### Experiment entry points

| Question | Command or file |
|---|---|
| Fixed dimension across four RN50 datasets and five seeds | `python scripts/run_matrix.py --suite budget` |
| Random sketch at matched uplink | `python scripts/run_matrix.py --suite byte_match` |
| Effect of label pairing, rank, scenes or client sampling | Set `--suite` to `shuffled_labels`, `rank`, `coverage`, `clients` or `participation`. The shared default condition comes from `budget`. |
| Matched deployment and routing controls | `python scripts/run_comnet_revision.py --datasets voc2012 --seeds 7`. Omit the two filters for all benchmark partitions. |
| Per-model central Gaussian privacy experiments | `python scripts/run_comnet_privacy.py --method task` and `python scripts/run_comnet_privacy.py --method random`. Each partition has five fresh noise draws per budget, so reruns vary. |
| ViT-B/32 transfer on VOC2012 and COCO2017 | Use `--model ViT-B-32` and that model's checkpoint during extraction. Place the four caches under `outputs/backbone_vitb32/features/` with suffix `_vitb32.npz`, then run `python scripts/run_fedscore_vitb32.py`. |

The allocation and ridge implementation is in [sketch.py](fedh_bcp/sketch.py). Scene fitting uses centrally cached training features. Seeded within-scene assignment creates eight clients, each observing three of four scenes. A holdout from each non-singleton client–scene cell supplies training-only calibration. The selected model is refitted on observed training data and scored on the evaluation partition. [Partitioning](fedh_bcp/regime.py) · [Metrics](fedh_bcp/metrics.py)

The reported **Diff. of minima** for NUS-WIDE in Table 11 is +9.433 mAP points. Across the five seeds, the lowest cluster mAP averages 62.441 for FedSCORE-T and 53.008 for Random-64.

### Appendix A.7 computation times

The benchmark times the client and server operations on synthetic float64 matrices sized to match the four seed-7 RN50 partitions. The inference batch contains 1,000 cached image features. Feature extraction, scene clustering and calibration are outside the timed region. [Timing script](scripts/timing_benchmark.py) · [Measurements used in the appendix](results/timing_results.json)

From the repository root, run the following in a POSIX shell. The script writes the new measurements to `outputs/timing/timing_results.json`. Each operation has one warm-up followed by 21 timed repetitions, except for the Full Fed3R server solve, which uses seven. The reported values are medians in milliseconds.

```sh
mkdir -p outputs/timing
(cd outputs/timing && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 REPS=21 python ../../scripts/timing_benchmark.py)
```

### Communication accounting

S1 counts final statistics uplink and projection delivery. S2 adds the inference heads, routing parameters and score standardization. S3 also estimates federated clustering, fit-stage statistics, calibration and refit messages. The training runs use centralized offline scene construction and calibration. S3 models a deployment that performs these operations across clients. Counts assume dense float32 payloads, preinstalled encoder weights, and a reliable transport. Unicast charges one copy per client, while broadcast charges one shared copy. The ledger lists the message, direction and byte count under each scenario. [Accounting code](scripts/comnet_traffic.py) · [Payload ledger](results/payload_ledger.csv)
