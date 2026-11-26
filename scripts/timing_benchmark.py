"""Shape-matched computation-time benchmark for FedSCORE-T (Appendix A.7).

The closed-form steps of FedSCORE-T are dense matrix products, one economy SVD,
one QR factorization, and small symmetric eigendecompositions. Their run time
depends on the matrix shapes, not on the feature values, so this script times
every step on synthetic matrices with the shapes of the evaluated configuration
(D = 1024, d = 64, eight clients, three scene blocks per client, four scenes,
seed-7 observed training sizes). Frozen-CLIP feature extraction (identical for
all methods), KMeans scene fitting, and the calibration grid search are not
timed.

Run single-threaded for a reproducible number:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python timing_benchmark.py
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json
import platform
import time

import numpy as np

D, d, C, J, A, R = 1024, 64, 8, 4, 3, 64
# name: (K, observed training images of seed 7, S2-matched random dimension at d = 64)
DATASETS = {
    "VOC2012": (20, 4287, 122),
    "VOC2007": (20, 3758, 122),
    "COCO2017": (80, 88715, 174),
    "NUS-WIDE": (21, 145300, 124),
}
REPS = int(os.environ.get("REPS", "15"))
LAM = 1e-2


def median_ms(fn, reps=REPS):
    fn()  # warm-up
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def spectral_ridge(S, H, lam):
    eta, Q = np.linalg.eigh(S)
    eta = np.maximum(eta, 0.0)
    pos = eta > 1e-10
    s_plus = eta[pos].mean() if pos.any() else 1.0
    eps = max(1e-8 * s_plus, 1e-12)
    den = np.maximum(eta + lam * s_plus, eps)
    return Q @ ((Q.T @ H) / den[:, None])


def run(name, K, n_obs, d_rand, rng):
    n_c = n_obs // C
    X = rng.standard_normal((n_c, D))
    Y = (rng.random((n_c, K)) < 0.1).astype(np.float64)
    blocks = np.array_split(np.arange(n_c), A)  # three scene cells of one client
    r = min(d, R, K)

    # ---- client, Round I ---------------------------------------------------
    def client_r1():
        return X.T @ Y, X.sum(0), Y.sum(0)

    # ---- server, Round I: aggregate C messages, center, SVD, complement ----
    msgs = [(rng.standard_normal((D, K)), rng.standard_normal(D), rng.random(K) * n_c)
            for _ in range(C)]
    Omega = rng.standard_normal((D, d - r)) if r < d else None

    def server_r1():
        M = sum(m[0] for m in msgs)
        sx = sum(m[1] for m in msgs)
        sy = sum(m[2] for m in msgs)
        Cxy = M - np.outer(sx, sy) / (C * n_c)
        U, _, _ = np.linalg.svd(Cxy, full_matrices=False)
        Ur = U[:, :r]
        if Omega is None:
            return Ur
        Om = Omega - Ur @ (Ur.T @ Omega)
        Qp, _ = np.linalg.qr(Om)
        return np.hstack([Ur, Qp])

    P = server_r1()

    # ---- client, Round II: project, then three scene blocks ----------------
    def client_r2(Pm):
        Z = X @ Pm
        out = []
        for idx in blocks:
            Zj, Yj, Xj = Z[idx], Y[idx], X[idx]
            out.append((Zj.T @ Zj, Zj.T @ Yj, Zj.sum(0), Yj.sum(0), Xj.sum(0), len(idx)))
        return out

    # ---- server, Round II: aggregate, J + 1 spectral ridge heads -----------
    scene_msgs = [[(np.cov(rng.standard_normal((d, 2 * d))) * n_c, rng.standard_normal((d, K)),
                    rng.standard_normal(d), rng.random(K), rng.standard_normal(D), n_c // A)
                   for _ in range(A)] for _ in range(C)]

    def server_r2():
        acc = {}
        for c in range(C):
            for a in range(A):
                j = (c + a) % J
                m = scene_msgs[c][a]
                if j not in acc:
                    acc[j] = [m[0].copy(), m[1].copy(), m[2].copy(), m[3].copy(), m[4].copy(), m[5]]
                else:
                    for t in range(5):
                        acc[j][t] += m[t]
                    acc[j][5] += m[5]
        heads = []
        tot = [sum(acc[j][t] for j in acc) for t in range(6)]
        for G, B, sz, sy, ux, n in [tot] + [acc[j] for j in acc]:
            S = G - np.outer(sz, sz) / n
            H = B - np.outer(sz, sy) / n
            W = spectral_ridge(S, H, LAM)
            b = sy / n - (sz / n) @ W
            mu = ux / n
            heads.append((W, b, mu / max(np.linalg.norm(mu), 1e-8)))
        return heads

    heads = server_r2()

    # ---- inference for 1,000 images -----------------------------------------
    Xt = rng.standard_normal((1000, D))
    Wg, bg, _ = heads[0]
    Ws = [h[0] for h in heads[1:]]
    bs = [h[1] for h in heads[1:]]
    mus = np.stack([h[2] for h in heads[1:]])

    def infer():
        Z = Xt @ P
        fg = Z @ Wg + bg
        cos = (Xt / np.linalg.norm(Xt, axis=1, keepdims=True)) @ mus.T
        q = np.exp((cos - cos.max(1, keepdims=True)) / 0.02)
        q /= q.sum(1, keepdims=True)
        f = fg.copy()
        for j in range(J):
            f += 0.5 * q[:, j:j + 1] * (Z @ Ws[j] + bs[j] - fg)
        return f

    # ---- references ----------------------------------------------------------
    Prand = np.linalg.qr(rng.standard_normal((D, d_rand)))[0]

    def fed3r_client():
        return X.T @ X, X.T @ Y, X.sum(0), Y.sum(0)

    Sfull = np.cov(rng.standard_normal((D, 2 * D))) * n_obs
    Hfull = rng.standard_normal((D, K))

    def fed3r_server():
        return spectral_ridge(Sfull, Hfull, LAM)

    res = {
        "K": K, "n_c": n_c, "r": r, "d_rand": d_rand,
        "client_round1_ms": median_ms(client_r1),
        "client_round2_ms": median_ms(lambda: client_r2(P)),
        "server_round1_ms": median_ms(server_r1),
        "server_round2_ms": median_ms(server_r2),
        "inference_1000_ms": median_ms(infer),
        "random_matched_client_ms": median_ms(lambda: client_r2(Prand)),
        "fed3r_client_ms": median_ms(fed3r_client),
        "fed3r_server_ms": median_ms(fed3r_server, reps=max(3, REPS // 3)),
        # multiply-add counts (x2 = floating-point operations) of the client uploads
        "client_round1_gflop": 2 * n_c * D * K / 1e9,
        "client_round2_gflop": (2 * n_c * D * d + 2 * n_c * d * d + 2 * n_c * d * K) / 1e9,
        "fed3r_client_gflop": (2 * n_c * D * D + 2 * n_c * D * K) / 1e9,
    }
    res["client_total_ms"] = res["client_round1_ms"] + res["client_round2_ms"]
    res["server_total_ms"] = res["server_round1_ms"] + res["server_round2_ms"]
    return res


def main():
    rng = np.random.default_rng(2606)
    info = {
        "machine": platform.machine(), "processor": platform.processor(),
        "python": platform.python_version(), "numpy": np.__version__,
        "threads": os.environ.get("OPENBLAS_NUM_THREADS"), "reps": REPS,
    }
    try:
        with open("/proc/cpuinfo") as f:
            info["cpu"] = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except Exception:
        pass
    out = {"environment": info, "results": {}}
    for name, (K, n_obs, d_rand) in DATASETS.items():
        out["results"][name] = run(name, K, n_obs, d_rand, rng)
        r = out["results"][name]
        print(f"{name:9s} n_c={r['n_c']:6d}  client R1 {r['client_round1_ms']:8.2f}  R2 {r['client_round2_ms']:8.2f}"
              f"  server R1 {r['server_round1_ms']:7.2f}  R2 {r['server_round2_ms']:7.2f}  infer {r['inference_1000_ms']:6.2f}"
              f"  rand-client {r['random_matched_client_ms']:8.2f}  fed3r client {r['fed3r_client_ms']:8.2f}"
              f"  server {r['fed3r_server_ms']:8.2f} ms")
    print(json.dumps(info))
    with open("timing_results.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
