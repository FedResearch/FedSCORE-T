"""E8: record-level central Gaussian noise on both FedSCORE-T aggregate rounds.

The curator is trusted. Independent noise draws are seeded by OS entropy.
Checkpoints contain utility metrics and public configuration only.
"""

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedh_bcp import sketch
from fedh_bcp.metrics import mean_average_precision
from scripts.run_comnet_revision import (
    CONFIG, DATASETS, ROOT, SEEDS, assign, cache_path, calibrate_with_weights,
    components, head_list, load, read_arrays, save, tensor,
)

BENCHMARKS = ("voc2012", "coco2017")
EPSILONS = (1, 4, 8)
DELTA = 1e-6
REPEATS = 5
PROTOCOL = "e8-v1"
OUT = ROOT / "privacy"


def accounting(k, epsilon, method="task"):
    log_delta = math.log(1 / DELTA)
    rho = (epsilon / (math.sqrt(log_delta + epsilon) + math.sqrt(log_delta))) ** 2
    sensitivity1 = math.sqrt(2 * k + 2)
    sensitivity2 = math.sqrt(2 * k + 4)
    if method == "random":
        return dict(rho=rho, rho_per_round=rho, sensitivity1=0., sensitivity2=sensitivity2,
                    sigma1=0., sigma2=sensitivity2/math.sqrt(2*rho))
    if method != "task":
        raise ValueError(method)
    # Each of the two Gaussian mechanisms gets rho/2.
    return dict(rho=rho, rho_per_round=rho / 2, sensitivity1=sensitivity1,
                sensitivity2=sensitivity2, sigma1=sensitivity1/math.sqrt(rho),
                sigma2=sensitivity2/math.sqrt(rho))


def hash_slots(names, namespace, modulus):
    prefix = namespace.encode() + b"/"
    def slot(name):
        digest = hashlib.blake2b(prefix + name.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little") % modulus
    return np.fromiter((slot(name) for name in names), dtype=np.int64, count=len(names))


def clip_rows_inplace(values):
    norms = np.sqrt(np.einsum("ij,ij->i", values, values, dtype=np.float64))
    # Leave headroom for rounding when the normalized row is stored as float32.
    values *= np.minimum(1.0, (1.0 - 1e-7) / np.maximum(norms, 1e-30))[:, None]
    return values


def discovery_sums(x, y, pools):
    d, k = x.shape[1], y.shape[1]
    cross = np.zeros((d, k))
    scene_sums = np.zeros((CONFIG.num_regimes, d))
    labels = np.zeros(k)
    count = 0
    for client in pools:
        for scene, ids in enumerate(client):
            for start in range(0, len(ids), 4096):
                batch = ids[start:start+4096]
                a, b = x[batch].astype(float), y[batch].astype(float)
                cross += a.T @ b
                scene_sums[scene] += a.sum(0)
                labels += b.sum(0)
                count += len(batch)
    return cross, scene_sums, labels, count


def gaussian(value, sigma, rng):
    if sigma == 0:
        return value
    return value + rng.normal(0.0, sigma, np.shape(value))


def release_projection(raw, sigma, rng):
    cross, scene_sums, target_sum, count = raw
    moment = gaussian(cross, sigma, rng)
    sx = gaussian(scene_sums.sum(0), sigma, rng)
    sy = gaussian(target_sum, sigma, rng)
    n = max(float(gaussian(count, sigma, rng)), 1.0)
    left = np.linalg.svd(moment - np.outer(sx, sy)/n, full_matrices=False)[0]
    width = min(CONFIG.task_rank, CONFIG.projection_dim, cross.shape[1])
    return sketch._orthonormal_completion(left[:, :width], cross.shape[0],
                                          CONFIG.projection_dim, CONFIG.projection_seed)


def release_scene_stats(clean, scene_sums, sigma, rng):
    gram = gaussian(clean.gram, sigma, rng)
    gram = (gram + gram.swapaxes(1, 2)) / 2
    counts = np.maximum(gaussian(clean.count, sigma, rng), 1.0)
    sums = gaussian(scene_sums, sigma, rng)
    centers = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
    return sketch.SketchStatistics(gram, gaussian(clean.cross, sigma, rng),
                                  gaussian(clean.feature_sum, sigma, rng),
                                  gaussian(clean.target_sum, sigma, rng), counts, centers)


def score_release(train, evaluation, aux, refs, holdouts, pools, raw, epsilon, device):
    x, y, logits = train
    v, vy, vlogits = evaluation
    if epsilon is None:
        sigma1 = sigma2 = 0.
        rng = None
    else:
        ledger = accounting(y.shape[1], epsilon)
        sigma1, sigma2 = ledger["sigma1"], ledger["sigma2"]
        rng = np.random.default_rng()  # Deliberately independent of all public split seeds.

    p = release_projection(raw, sigma1, rng)
    z = clip_rows_inplace(x @ p)
    clean = sketch._accumulate_sketch(z, x, y, pools, CONFIG.num_regimes)
    released = release_scene_stats(clean, raw[1], sigma2, rng)
    return evaluate_release(train, evaluation, aux, refs, holdouts, z, p, released, device)


def evaluate_release(train, evaluation, aux, refs, holdouts, z, p, released, device):
    x,y,logits=train
    v,vy,vlogits=evaluation
    systems = sketch._systems(released)
    reliability = released.count / (released.count + CONFIG.scene_shrinkage)

    def weights(data):
        return sketch._routes(data, released.centers, CONFIG.scene_temperature) * reliability

    az, ay, al = z[aux], y[aux], logits[aux]
    aw = weights(x[aux])
    chosen = calibrate_with_weights(az, refs, aw, systems, holdouts, ay, al, device)
    heads = head_list(systems, chosen.ridge)
    base, residual = components(az[refs], heads, tensor(aw[refs], device), device)
    reference = base + chosen.scene_scale * residual
    mean = reference.mean(0)
    sd = reference.std(0, unbiased=False).clamp_min(1e-8)
    base, residual = components(clip_rows_inplace(v @ p), heads, tensor(weights(v), device), device)
    scores = ((base + chosen.scene_scale*residual - mean)/sd).cpu().numpy()
    cm, cs = sketch._standardize(al[refs])
    scores += chosen.clip_scale * ((vlogits-cm)/cs)
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite E8 evaluation scores")
    return dict(mAP=mean_average_precision(vy, scores), selected=vars(chosen))


def case_path(root, dataset, seed, epsilon, repeat):
    name = "clean" if epsilon is None else f"eps{epsilon}_draw{repeat}"
    return root / "runs" / dataset / str(seed) / f"{name}.json"


def run(dataset, seed, train, evaluation, names, bucket, device, root, method="task"):
    x, y, _ = train
    aux = np.flatnonzero(bucket < 10)
    refs = np.flatnonzero(bucket[aux] < 5)
    clients = hash_slots(names, f"{PROTOCOL}/client/{dataset}/{seed}", CONFIG.num_clients)
    holdouts = [np.flatnonzero((bucket[aux] >= 5) & (clients[aux] == c))
                for c in range(CONFIG.num_clients)]
    cases = [(None, 0)] + [(e, i) for e in EPSILONS for i in range(1, REPEATS+1)]
    pending = []
    for epsilon, repeat in cases:
        path = case_path(root, dataset, seed, epsilon, repeat)
        config = dict(protocol=PROTOCOL, dataset=dataset, seed=seed, epsilon=epsilon,
                      delta=None if epsilon is None else DELTA, repeat=repeat)
        if method == "random":
            config.update(method="random", projection_seed=CONFIG.projection_seed,private_releases=1)
        if path.exists():
            cached = load(path)
            if cached.get("method", "task") != method or any(cached.get(key) != value for key, value in config.items()) or not 0 <= cached["mAP"] <= 1:
                raise ValueError(f"Invalid E8 checkpoint: {path}")
        else:
            pending.append((path, config))
    if not pending:
        return
    # Fit only on the fixed auxiliary features. Every other record receives
    # a pointwise assignment, independent of the other private records.
    _, scene = assign(x[aux], x, seed, False)
    pools = []
    for c in range(CONFIG.num_clients):
        keep = (bucket >= 10) & (clients == c)
        visible = {(c+i) % CONFIG.num_regimes for i in CONFIG.stage_offsets}
        pools.append([np.flatnonzero(keep & (scene == j)) if j in visible else np.empty(0, dtype=int)
                      for j in range(CONFIG.num_regimes)])
    if method == "random":
        p=sketch._public_projection(x.shape[1],CONFIG.projection_dim,CONFIG.projection_seed)
        z=clip_rows_inplace(x@p)
        clean=sketch._accumulate_sketch(z,x,y,pools,CONFIG.num_regimes)
        scene_sums=np.zeros((CONFIG.num_regimes,x.shape[1]))
        for client in pools:
            for j,ids in enumerate(client):
                scene_sums[j]+=x[ids].sum(0,dtype=np.float64)
        observed=int(clean.count.sum())
    else:
        raw = discovery_sums(x, y, pools)
        observed=raw[-1]
    for path, config in pending:
        eps=config["epsilon"]
        if method == "random":
            sigma=0. if eps is None else accounting(y.shape[1],eps,"random")["sigma2"]
            released=release_scene_stats(clean,scene_sums,sigma,np.random.default_rng())
            metrics=evaluate_release(train,evaluation,aux,refs,holdouts,z,p,released,device)
        else:
            metrics = score_release(train, evaluation, aux, refs, holdouts, pools, raw, eps, device)
        result = dict(**config, **metrics, auxiliary_rows=len(aux), reference_rows=len(refs),
                      calibration_rows=sum(len(ids) for ids in holdouts))
        if config["epsilon"] is None:
            result["observed_fit_rows"] = observed
        save(path, result)
        print(dataset, seed, path.stem, f"{100*metrics['mAP']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method",choices=("task","random"),default="task")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(limits=2), torch.inference_mode():
        for dataset in args.datasets:
            train_path, eval_path, _ = DATASETS[dataset]
            train_path = cache_path(train_path, args.feature_root)
            train = read_arrays(train_path)
            evaluation = read_arrays(cache_path(eval_path, args.feature_root))
            clip_rows_inplace(train[0])
            clip_rows_inplace(evaluation[0])
            if not np.all((train[1] == 0) | (train[1] == 1)):
                raise ValueError("E8 assumes binary multi-hot labels")
            with np.load(train_path, allow_pickle=False) as data:
                names = [str(s).replace(chr(92), "/").rsplit("/", 1)[-1] for s in data["paths"]]
            if len(set(names)) != len(train[0]):
                raise ValueError("Expected one distinct image identifier per training record")
            bucket = hash_slots(names, f"{PROTOCOL}/aux/{dataset}", 100)
            for seed in args.seeds:
                root=args.output or (OUT if args.method=="task" else OUT/"random64")
                run(dataset, seed, train, evaluation, names, bucket, args.device, root,args.method)
            del train, evaluation


if __name__ == "__main__":
    main()
