"""Five-seed COMNET experiments on the original frozen RN50 archives.

Reuse scene assignments, projections, and sufficient statistics within a seed.
CUDA batches the original client-weighted AP grid, with stable sorts and
float64 heads. Each completed run is checkpointed individually.
"""

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.cluster import KMeans, MiniBatchKMeans
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedh_bcp import sketch
from fedh_bcp.datasets import check_prompt_order
from fedh_bcp.metrics import mean_average_precision
from fedh_bcp.regime import _observed_pools, _partition_pools, _split_pools
from scripts.comnet_traffic import matched
from scripts.run_matrix import DATASETS, SEEDS

ROOT = Path("outputs/comnet_revision")
CONFIG = sketch.SketchConfig(projection_dim=64)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def assign(x, v, seed, spherical):
    model = (MiniBatchKMeans(n_clusters=4, random_state=seed, n_init=10,
                             batch_size=4096, max_no_improvement=20,
                             reassignment_ratio=0.01) if len(x) > 50000 else
             KMeans(n_clusters=4, random_state=seed, n_init=10))
    if not spherical:
        with threadpool_limits(limits=1):
            return model.fit_predict(x), model.predict(v)
    # Positive row scaling does not affect cosine argmax. Avoid allocating a
    # second full feature archive by updating unit-vector sums in chunks.
    rng = np.random.default_rng(seed)
    centers = unit(x[rng.choice(len(x), 4, replace=False)].astype(float))
    previous = None
    for iteration in range(301):
        labels = np.concatenate([(chunk @ centers.T).argmax(1)
                                 for chunk in np.array_split(x, max(1, len(x)//4096))])
        if previous is not None and np.array_equal(labels, previous):
            return labels, (v @ centers.T).argmax(1)
        if iteration == 300:
            raise RuntimeError("spherical Lloyd iterations did not converge")
        sums = np.zeros_like(centers)
        for start in range(0, len(x), 4096):
            block = unit(x[start:start + 4096])
            mask = labels[start:start + len(block)]
            for j in range(4):
                sums[j] += block[mask == j].sum(0, dtype=float)
        if np.any(np.linalg.norm(sums, axis=1) == 0):
            raise ValueError("empty spherical scene")
        centers = unit(sums)
        previous = labels


def cross_moment(x, y, indices):
    cross = np.zeros((x.shape[1], y.shape[1]))
    sx, sy = np.zeros(x.shape[1]), np.zeros(y.shape[1])
    for start in range(0, len(indices), 4096):
        ids = indices[start:start + 4096]
        a, b = x[ids].astype(float), y[ids].astype(float)
        sx += a.sum(0)
        sy += b.sum(0)
        cross += a.T @ b
    return cross - np.outer(sx, sy) / len(indices)


def energy(p, moment):
    return float(np.square(p.T @ moment).sum() / np.square(moment).sum())


def geometry(x, centers):
    norms = np.linalg.norm(x, axis=1)
    dot = x @ centers.T
    cosine = dot / np.maximum(norms[:, None] * np.linalg.norm(centers, axis=1), 1e-12)
    dist = norms[:, None]**2 + np.square(centers).sum(1) - 2 * dot
    return cosine, dist, norms


class Stage:
    def __init__(self, pools, x, y, v, spherical=False):
        self.pools = pools
        self.clients = [np.concatenate(parts) for parts in pools]
        self.ids = np.concatenate(self.clients)
        self.cross = cross_moment(x, y, self.ids)
        self.left = np.linalg.svd(self.cross, full_matrices=False)[0]
        self.bases = {}
        sums = np.zeros((4, x.shape[1]))
        counts = np.zeros(4)
        for parts in pools:
            for j, ids in enumerate(parts):
                if len(ids):
                    samples = x[ids]
                    sums[j] += (unit(samples) if spherical else samples).sum(0)
                    counts[j] += len(ids)
        active = counts > 0
        self.means = sums[active] / counts[active, None]
        self.reliability = counts[active] / (counts[active] + CONFIG.scene_shrinkage)
        self.train_geo = geometry(x, self.means)
        self.eval_geo = geometry(v, self.means)

    def weights(self, route, evaluation=False):
        cos, dist, _ = self.eval_geo if evaluation else self.train_geo
        if route == "hard":
            weights = np.eye(dist.shape[1])[dist.argmin(1)]
        else:
            scores = cos if route in ("cos", "sphere") else -dist / np.median(self.train_geo[1][self.ids])
            scores = scores / CONFIG.scene_temperature
            weights = np.exp(scores - scores.max(1, keepdims=True))
            weights /= weights.sum(1, keepdims=True)
        return weights * self.reliability

    def projection(self, method, d, r, x, k):
        if method == "random" or r == 0:
            return sketch._public_projection(x.shape[1], d, CONFIG.projection_seed)
        if method == "task":
            basis = self.left
        elif method in self.bases:
            basis = self.bases[method]
        elif method == "range":
            # Independent public random probe stream per client. The four
            # additive fields have the same shapes as the supervised message.
            cross, sx, so = np.zeros((x.shape[1], k)), np.zeros(x.shape[1]), np.zeros(k)
            for client, ids in enumerate(self.clients):
                rng = np.random.default_rng([CONFIG.projection_seed, client, 1709])
                for start in range(0, len(ids), 4096):
                    block = x[ids[start:start + 4096]].astype(float)
                    omega = rng.normal(size=(len(block), k))
                    cross += block.T @ omega
                    sx += block.sum(0)
                    so += omega.sum(0)
            basis = np.linalg.svd(cross - np.outer(sx, so)/len(self.ids), full_matrices=False)[0]
            self.bases[method] = basis
        elif method == "pca":
            cov = np.zeros((x.shape[1], x.shape[1]))
            sx = np.zeros(x.shape[1])
            for start in range(0, len(self.ids), 4096):
                block = x[self.ids[start:start+4096]].astype(float)
                cov += block.T @ block
                sx += block.sum(0)
            basis = np.linalg.eigh(cov - np.outer(sx, sx)/len(self.ids))[1][:, ::-1]
            self.bases[method] = basis
        else:
            raise ValueError(method)
        width = d if method == "pca" else min(r, k, d)
        return sketch._orthonormal_completion(basis[:, :width], x.shape[1], d, CONFIG.projection_seed)


def tensor(a, device):
    return torch.as_tensor(a, device=device)


def components(z, heads, weights, device):
    z = tensor(z, device).double()
    w, b = heads[0]
    g = z @ tensor(w, device) + tensor(b, device)
    s = torch.zeros_like(g)
    for j, (wj, bj) in enumerate(heads[1:]):
        s += (z @ tensor(wj-w, device) + tensor(bj-b, device)) * weights[:, j:j+1]
    return g, s


def head_list(systems, ridge):
    g, scenes = systems
    return [sketch._solve(system, ridge) for system in [g, *scenes]]


def calibrate(z, stage, systems, route, holdouts, y, logits, device):
    return calibrate_with_weights(z, stage.ids, stage.weights(route), systems, holdouts, y, logits, device)


def calibrate_with_weights(z, reference_ids, route_weights, systems, holdouts, y, logits, device, config=CONFIG):
    weights = tensor(route_weights, device)
    clip_mean, clip_std = sketch._standardize(logits[reference_ids])
    ids = np.concatenate(holdouts)
    clip = tensor(((logits[ids] - clip_mean)/clip_std).T.copy(), device)
    alphas = tensor(np.array(config.scene_scale_candidates), device)
    betas = tensor(np.array(config.clip_scale_candidates), device)
    total = sum(len(part) for part in holdouts if np.any(y[part]))
    clients = []
    offset = 0
    for part in holdouts:
        good = y[part].sum(0) > 0
        if good.any():
            truth = tensor(y[part][:, good].T.copy(), device)
            positions = torch.arange(1, len(part)+1, device=device, dtype=torch.float64)
            clients.append((slice(offset, offset+len(part)), tensor(np.flatnonzero(good), device),
                            truth, positions))
        offset += len(part)
    candidates = []
    for ridge in config.ridge_candidates:
        g, s = components(z, head_list(systems, ridge), weights, device)
        # Reference moments by scene scale, with the same population variance
        # used by numpy.std in the main experiment.
        ref = tensor(reference_ids, device)
        gf, sf = g[ref], s[ref]
        gm, sm = gf.mean(0), sf.mean(0)
        gc, sc = gf - gm, sf - sm
        a = alphas[:, None]
        mean = gm + a * sm
        var = gc.square().mean(0) + 2*a*(gc*sc).mean(0) + a.square()*sc.square().mean(0)
        sd = torch.sqrt(var.clamp_min(1e-16))
        take = tensor(ids, device)
        core = ((g[take].T[None] + alphas[:, None, None]*s[take].T[None] -
                 mean[:, :, None]) / sd[:, :, None])
        weighted = torch.zeros((len(alphas), len(betas)), dtype=torch.float64, device=device)
        for sl, good, truth, positions in clients:
            scores = (core[:, None, good, sl] +
                      betas[None, :, None, None] * clip[None, None, good, sl])
            order = torch.argsort(scores, dim=-1, descending=True, stable=True)
            hits = torch.gather(truth.expand_as(scores), -1, order)
            ap = ((hits.cumsum(-1) / positions) * hits).sum(-1) / truth.sum(-1)
            weighted += ap.mean(-1) * len(positions)
        for alpha, row in zip(config.scene_scale_candidates, (weighted/total).cpu().numpy()):
            for beta, score in zip(config.clip_scale_candidates, row):
                candidates.append(sketch.Candidate(ridge, alpha, beta, float(score)))
    return sketch._select(candidates, config.calibration_tolerance)


def execute(job, train, valid, fit, full, holdouts, group, eval_cross, device, sensitivity_mask=None,
            *, config=CONFIG, return_scores=False):
    method, d, r, route = job
    x, y, logits = train
    v, vy, vlogits = valid
    def make_basis(stage):
        if method in ("cca","shuffled") or (method=="random" and config.projection_seed!=CONFIG.projection_seed):
            return sketch._projection(x,y,stage.ids,config)
        return stage.projection(method,d,r,x,y.shape[1])

    projection = make_basis(fit)
    z = x @ projection
    sys_fit = sketch._systems(sketch._accumulate_sketch(z, x, y, fit.pools, 4))
    choice = calibrate_with_weights(z,fit.ids,fit.weights(route),sys_fit,holdouts,y,logits,device,config)
    p = make_basis(full)
    if method != "random":
        z = x @ p
    heads = head_list(sketch._systems(sketch._accumulate_sketch(z, x, y, full.pools, 4)), choice.ridge)
    weights = tensor(full.weights(route), device)
    g, s = components(z, heads, weights, device)
    reference = (g + choice.scene_scale*s)[tensor(full.ids, device)]
    mean, std = reference.mean(0), reference.std(0, unbiased=False).clamp_min(1e-8)
    g, s = components(v @ p, heads, tensor(full.weights(route, True), device), device)
    scores = ((g + choice.scene_scale*s - mean)/std).cpu().numpy()
    cm, cs = sketch._standardize(logits[full.ids])
    scores += choice.clip_scale*((vlogits-cm)/cs)
    result = dict(mAP=mean_average_precision(vy, scores), selected=vars(choice),
                  cluster_mAP=[mean_average_precision(vy[group == j], scores[group == j]) for j in range(4)],
                  train_energy=energy(p, full.cross), eval_energy=energy(p, eval_cross))
    if sensitivity_mask is not None:
        result["near_duplicate_filtered_mAP"] = mean_average_precision(
            vy[sensitivity_mask], scores[sensitivity_mask])
    if method == "task" and d == 64 and r == 64 and route == "cos":
        rank = min(r,y.shape[1])
        restored = sketch._orthonormal_completion(p[:, :rank].astype(float), x.shape[1], d,
                                                  CONFIG.projection_seed)
        result["basis_wire_max_abs_error"] = float(np.abs(restored-p).max())
    return (result, scores) if return_scores else result


def jobs(k):
    dims = {96,112,128,144,160,176,192,208}
    # Measure exact deployment matches for both transmission policies alongside
    # the planned frontier. Original 32/64/128/256 sweeps are available.
    dims.update(matched(k, scenario, wire, basis) for scenario in ("S1","S2","S3")
                for wire in ("unicast","broadcast") for basis in ("basis","full"))
    for target in (32,64,128,256):
        dims.add(matched(k,"S2","unicast","basis",target))
    for target in (32,64):
        dims.add(sketch.byte_matched_random_dimension(1024,k,target,8,3))
    main = [("task",64,64,"cos"), ("random",64,0,"cos")]
    main.extend((m,64,64, "cos") for m in ("range","pca"))
    main.extend((m,64,r,route) for route in ("soft","hard","sphere")
                for m,r in (("task",64),("random",0)))
    main.extend(("random",d,0,"cos") for d in sorted(dims | {32,256}))
    main.extend(("task",d,64,"cos") for d in (32,128,256))
    main.extend(("task",64,r,"cos") for r in (4,8,16,32) if r < min(k,64))
    return main


def key(job):
    return "%s_d%d_r%d_%s" % job


def run(dataset, seed, train, valid, device, verify=False):
    x,y,_ = train
    v,vy,_ = valid
    k = y.shape[1]
    folder = ROOT/"runs"/dataset/str(seed)
    eval_cross = cross_moment(v, vy, np.arange(len(v)))
    for spherical in (False, True):
        todo = [j for j in jobs(k) if (j[3] == "sphere") == spherical and (
                not (folder/(key(j)+".json")).exists() or
                (verify and j[3]=="cos" and j[1]==64 and j[0] in ("task","random")))]
        if not todo:
            continue
        labels, group = assign(x, v, seed, spherical)
        pools = _observed_pools(_partition_pools(labels,8,4,seed), CONFIG.stage_offsets,4)
        fit_pools, held = _split_pools(pools,0.1,seed)
        fit, full = (Stage(p, x, y, v, spherical) for p in (fit_pools, pools))
        holdouts = [np.concatenate(parts) for parts in held]
        cos, dist, norms = full.train_geo
        vc, vd, _ = full.eval_geo
        save(folder/("spherical_geometry.json" if spherical else "geometry.json"),
             dict(train_assignment_cos=float(np.mean(labels==cos.argmax(1))),
                  eval_assignment_cos=float(np.mean(group==vc.argmax(1))),
                  train_same_means=float(np.mean(dist.argmin(1)==cos.argmax(1))),
                  eval_same_means=float(np.mean(vd.argmin(1)==vc.argmax(1))),
                  center_norms=np.linalg.norm(full.means,axis=1).tolist(),
                  feature_norm_cv=float(norms.std()/norms.mean()),
                  cluster_sizes=np.bincount(group,minlength=4).tolist(),
                  positive_labels=[int((vy[group==j].sum(0)>0).sum()) for j in range(4)],
                  observed_train=len(full.ids)))
        for job in todo:
            start = time.perf_counter()
            m,d,r,route = job
            mask = None
            if dataset == "nuswide" and job in [("task",64,64,"cos"),("random",64,0,"cos")]:
                nearest = np.genfromtxt(Path(__file__).resolve().parents[1] / "manifests/nuswide_query_nearest.csv",
                                        delimiter=",", names=True)
                mask = nearest["rn50_cosine"] <= 0.99
                if len(mask) != len(vy):
                    raise ValueError("Expected the published TC21 query order")
            result = execute(job,train,valid,fit,full,holdouts,group,eval_cross,device,mask)
            result.update(dataset=dataset,seed=seed,method=m,dimension=d,rank=r,route=route)
            save(folder/(key(job)+".json"), result)
            print(dataset,seed,key(job),round(100*result["mAP"],4),f"{time.perf_counter()-start:.1f}s",flush=True)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        check_prompt_order(archive)
        return tuple(archive[name] for name in ("features","targets","logits"))


def cache_path(path, root):
    if root is None:
        return path
    hits = list(root.rglob(path.name))
    if len(hits) != 1:
        raise ValueError(f"Expected one copy of {path.name} under {root}, found {len(hits)}")
    return hits[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS))
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--feature-root",type=Path,help="Locate the original NPZ files by name in this directory.")
    parser.add_argument("--verify",action="store_true",help="Recheck default anchors and every retained rank.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(limits=2), torch.inference_mode():
        for name in args.datasets:
            tpath, vpath, _ = DATASETS[name]
            train, valid = (read_arrays(cache_path(p,args.feature_root)) for p in (tpath,vpath))
            for seed in args.seeds:
                run(name,seed,train,valid,args.device,args.verify)
            del train, valid
