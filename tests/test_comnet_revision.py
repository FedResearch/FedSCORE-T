import numpy as np

from scripts.comnet_traffic import matched, traffic
from scripts.run_comnet_revision import CONFIG, Stage


def test_deployment_matches_and_broadcast_copies():
    for k, expected in ((20,122),(80,174),(21,124)):
        d = matched(k,"S2","unicast","basis")
        assert d == expected
        u, down, _, _ = traffic(k,64,True,"S2","unicast","basis")
        ub, broadcast, _, _ = traffic(k,64,True,"S2","broadcast","basis")
        assert (ub,broadcast*8) == (u,down)
        target = u + down
        errors = [abs(sum(traffic(k,n,False,"S2","unicast","basis")[:2])-target)
                  for n in (d-1,d,d+1)]
        assert errors[1] < min(errors[0],errors[2])
        u3,d3,ups,downs = traffic(k,64,True,"S3","unicast","basis")
        assert u3 == sum(ups.values()) and d3 == sum(downs.values())
        assert ups["refit_score_moments"] > 0 and downs["fit_candidates"] > 0


def test_unlabelled_ranges_match_direct_centered_matrices():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(48,10)).astype("float32")
    y = rng.integers(2,size=(48,3)).astype("float32")
    parts = [[np.arange(c*24+j*6,c*24+(j+1)*6) for j in range(4)] for c in range(2)]
    stage = Stage(parts,x,y,x[:10])
    noise = np.concatenate([np.random.default_rng([CONFIG.projection_seed,c,1709]).normal(size=(24,3))
                            for c in range(2)])
    xc = x.astype(float)-x.mean(0,dtype=float)
    oracle = np.linalg.svd(xc.T@(noise-noise.mean(0)),full_matrices=False)[0]
    projection = stage.projection("range",5,3,x,3)
    np.testing.assert_allclose(oracle@oracle.T,projection[:,:3]@projection[:,:3].T,atol=1e-6)
    pcs = np.linalg.svd(xc,full_matrices=False)[2][:5].T
    p = stage.projection("pca",5,3,x,3)
    np.testing.assert_allclose(pcs@pcs.T,p@p.T,atol=1e-6)
    for mode in ("cos","soft","hard"):
        routes = stage.weights(mode)/stage.reliability
        np.testing.assert_allclose(routes.sum(1),1)
    np.testing.assert_array_equal(stage.weights("hard").argmax(1),
                                  np.square(x[:,None,:]-stage.means[None,:,:]).sum(2).argmin(1))
