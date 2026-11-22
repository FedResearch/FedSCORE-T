"""Dense float32 payloads for the three COMNET deployment scenarios."""

from fedh_bcp.sketch import communication_upload_mib


def traffic(k, d, task, scenario, downlink, projection):
    D, C, J, A, T = 1024, 8, 4, 3, 20
    ridges, alphas, betas = 7, 7, 5
    copies = C if downlink == "unicast" else 1
    charge = communication_upload_mib(D, k, d, C, A, task_aware=task)
    final_up = round(charge["total_upload_mib"] * 2**20)
    p = D * (min(d, 64, k) if projection == "basis" else d) if task else 0
    heads = (J + 1) * (d + 1) * k
    geometry = J * (D + 1)
    up = {"final_statistics": final_up}
    down = {"final_projection": 4 * copies * p}
    if scenario in ("S2", "S3"):
        down["inference_heads_geometry_scales"] = 4 * copies * (heads + geometry + 3)
        down["inference_standardization"] = 4 * copies * 4 * k
    if scenario == "S3":
        # Public initial centers, then one server transmission per Lloyd update.
        up["lloyd"] = 4 * C * T * J * (D + 1)
        down["lloyd"] = 4 * copies * T * J * D
        up["fit_statistics"] = final_up
        down["fit_projection"] = 4 * copies * p
        down["fit_candidates"] = 4 * copies * (ridges * heads + geometry)
        # For each ridge use sums of g,s,g²,s²,gs. Fit sample counts already
        # travel in the fit statistics. CLIP needs another two label-wise sums.
        moments = (5 * ridges + 2) * k
        up["fit_score_moments"] = 4 * C * moments
        down["fit_score_moments"] = 4 * copies * moments
        up["holdout_scores_and_weight"] = 4 * C * (ridges * alphas * betas + 1)
        # Clients receive the final heads first and return score moments before
        # receiving the final normalization constants included in S2.
        up["refit_score_moments"] = 4 * C * 4 * k
    return sum(up.values()), sum(down.values()), up, down


def matched(k, scenario, downlink, projection, task_dim=64):
    def total(d, task):
        uplink, down, _, _ = traffic(k, d, task, scenario, downlink, projection)
        return uplink + down
    target = total(task_dim, True)
    return min(range(1, 1025), key=lambda d: (abs(total(d, False) - target), d))
