import numpy as np

from fedh_bcp import sketch
from scripts.run_comnet_privacy import (
    CONFIG, DELTA, EPSILONS, accounting, clip_rows_inplace, discovery_sums,
    hash_slots, release_projection, release_scene_stats,
)


def test_joint_sensitivities_and_two_round_budget():
    for k in (20, 80):
        x = np.array([1., 0.])
        z = x[:1]
        y = np.ones(k)
        round1 = np.r_[np.outer(x,y).ravel(), x, y, 1.]
        round2 = np.r_[np.outer(z,z).ravel(), np.outer(z,y).ravel(), z, y, x, 1.]
        for eps in EPSILONS:
            book = accounting(k, eps)
            rho = 0.
            for i, message in enumerate((round1, round2), 1):
                np.testing.assert_allclose(np.linalg.norm(message), book[f"sensitivity{i}"])
                rho += np.linalg.norm(message)**2 / (2 * book[f"sigma{i}"]**2)
            np.testing.assert_allclose(rho + 2*np.sqrt(rho*np.log(1/DELTA)), eps)
            single = accounting(k, eps, "random")
            assert single["sigma1"] == 0
            random_rho = np.linalg.norm(round2)**2 / (2 * single["sigma2"]**2)
            np.testing.assert_allclose(random_rho, rho)
            np.testing.assert_allclose(single["sigma2"], book["sigma2"] / np.sqrt(2))


def test_private_record_has_stable_assignment_and_bounded_norm():
    names = ["a.jpg", "b.jpg", "c.jpg"]
    for ns, size in (("public",100),("client",8)):
        slots = hash_slots(names, ns, size)
        np.testing.assert_array_equal(hash_slots(["extra",*names[::-1]],ns,size)[1:], slots[::-1])
    rng = np.random.default_rng(31)
    for dtype in (np.float32, np.float64):
        x = rng.normal(size=(51,1024)).astype(dtype)
        x[0] *= 0.
        np.testing.assert_array_less(np.linalg.norm(clip_rows_inplace(x).astype(float),axis=1), 1.)


def test_noiseless_release_matches_direct_moments_and_perturbs_all_scene_fields():
    rng = np.random.default_rng(18)
    x = clip_rows_inplace(rng.normal(size=(80,72)))
    y = rng.integers(2,size=(80,5)).astype(float)
    pools = [[np.arange(c*40 + s*10, c*40 + (s+1)*10) for s in range(4)] for c in range(2)]
    raw = discovery_sums(x,y,pools)
    np.testing.assert_allclose(raw[0], x.T@y)
    np.testing.assert_allclose(raw[1].sum(0), x.sum(0))
    np.testing.assert_array_equal(raw[2], y.sum(0))
    assert raw[3] == len(y)
    p = release_projection(raw, 0., None)
    cross = (x-x.mean(0)).T @ (y-y.mean(0))
    np.testing.assert_allclose(p @ (p.T@cross), cross, atol=1e-6)
    stats = sketch._accumulate_sketch(x@p,x,y,pools,CONFIG.num_regimes)
    clean = release_scene_stats(stats,raw[1],0.,None)
    noisy = release_scene_stats(stats,raw[1],.1,rng)
    for field in vars(stats):
        np.testing.assert_allclose(getattr(clean,field),getattr(stats,field))
        assert not np.allclose(getattr(clean,field),getattr(noisy,field))
    np.testing.assert_allclose(noisy.gram,noisy.gram.swapaxes(1,2))
    p2 = release_projection(raw, 1., rng)
    assert not np.allclose(p@p.T,p2@p2.T)
