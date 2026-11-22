"""Communication-bounded federated full-covariance adaptation.

FedSCORE replaces the diagonal discriminant used by FedMixH-BCP with a
communication-bounded, full-covariance ridge head.  The random baseline uses
one sufficient-statistics round.  The task-aware variant first aggregates a
label cross-moment and then uses a second round for sketched covariance
statistics.  No sample feature or gradient is communicated.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Sequence

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from threadpoolctl import threadpool_limits

from .metrics import average_precision, mean_average_precision
from .regime import _observed_pools, _partition_pools, _split_pools


@dataclass(frozen=True)
class SketchConfig:
    num_clients: int = 8
    num_regimes: int = 4
    stage_offsets: tuple[int, ...] = (0, 1, 2, 0)
    calibration_fraction: float = 0.1
    client_fraction: float = 1.0
    projection_dim: int = 256
    projection_seed: int = 2606
    projection_mode: str = "random"
    projection_label_mode: str = "true"
    task_rank: int = 64
    cca_feature_ridge: float = 0.1
    cca_label_ridge: float = 0.1
    ridge_candidates: tuple[float, ...] = (
        0.0,
        1e-4,
        1e-3,
        1e-2,
        1e-1,
        1.0,
        10.0,
    )
    scene_scale_candidates: tuple[float, ...] = (
        0.0,
        0.125,
        0.25,
        0.5,
        1.0,
        1.5,
        2.0,
    )
    clip_scale_candidates: tuple[float, ...] = (0.0, 0.125, 0.25, 0.5, 1.0)
    scene_temperature: float = 0.02
    scene_shrinkage: float = 1000.0
    calibration_tolerance: float = 0.001
    seed: int = 7


@dataclass(frozen=True)
class SketchStatistics:
    gram: np.ndarray
    cross: np.ndarray
    feature_sum: np.ndarray
    target_sum: np.ndarray
    count: np.ndarray
    centers: np.ndarray


@dataclass(frozen=True)
class RidgeSystem:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    cross_covariance: np.ndarray
    mean_feature: np.ndarray
    mean_target: np.ndarray
    ridge_scale: float


@dataclass(frozen=True)
class Candidate:
    ridge: float
    scene_scale: float
    clip_scale: float
    calibration_map: float


def communication_upload_mib(
    input_dim: int,
    classes: int,
    sketch_dim: int,
    num_clients: int,
    regimes_per_client: int,
    *,
    task_aware: bool,
    full_cca: bool = False,
) -> dict[str, float]:
    """Return dense-float32 uplink accounting for the FedSCORE protocol.

    Gram matrices are deliberately counted as dense matrices rather than packed
    triangles.  Keeping this calculation in one function makes communication-
    matched baselines use exactly the same accounting as reported runs.
    """

    if min(input_dim, classes, sketch_dim, num_clients, regimes_per_client) <= 0:
        raise ValueError("communication dimensions and counts must be positive")
    if full_cca and not task_aware:
        raise ValueError("full_cca requires task_aware=True")
    moment_floats_per_client = input_dim * classes + input_dim + classes + 1
    if full_cca:
        # A classical CCA subspace additionally needs both within-view second
        # moments.  Count dense matrices so this stronger supervised baseline
        # cannot be mistaken for a communication-matched FedSCORE variant.
        moment_floats_per_client += input_dim * input_dim + classes * classes
    sketch_floats_per_regime = (
        sketch_dim * sketch_dim
        + sketch_dim * classes
        + sketch_dim
        + classes
        + input_dim
        + 1
    )
    moment_mib = (
        4.0 * num_clients * moment_floats_per_client / (1024.0**2)
        if task_aware
        else 0.0
    )
    sketch_mib = (
        4.0
        * num_clients
        * regimes_per_client
        * sketch_floats_per_regime
        / (1024.0**2)
    )
    return {
        "moment_upload_mib": moment_mib,
        "sketch_upload_mib": sketch_mib,
        "total_upload_mib": moment_mib + sketch_mib,
    }


def byte_matched_random_dimension(
    input_dim: int,
    classes: int,
    task_sketch_dim: int,
    num_clients: int,
    regimes_per_client: int,
) -> int:
    """Choose the random-sketch dimension closest to task-aware total bytes.

    The integer dimension minimizes the absolute dense-float32 uplink mismatch.
    If two dimensions tie, the non-exceeding one is preferred.  The returned
    value is bounded by the original feature dimension.
    """

    target = communication_upload_mib(
        input_dim,
        classes,
        task_sketch_dim,
        num_clients,
        regimes_per_client,
        task_aware=True,
    )["total_upload_mib"]
    candidates = range(1, input_dim + 1)

    def key(dimension: int) -> tuple[float, bool, int]:
        cost = communication_upload_mib(
            input_dim,
            classes,
            dimension,
            num_clients,
            regimes_per_client,
            task_aware=False,
        )["total_upload_mib"]
        return abs(cost - target), cost > target, dimension

    return min(candidates, key=key)


def _public_projection(input_dim: int, output_dim: int, seed: int) -> np.ndarray:
    if not 0 < output_dim <= input_dim:
        raise ValueError("projection_dim must be in [1, input_dim]")
    if output_dim == input_dim:
        return np.eye(input_dim, dtype=np.float32)
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((input_dim, output_dim), dtype=np.float64)
    projection, _ = np.linalg.qr(matrix, mode="reduced")
    return projection.astype(np.float32)


def _task_aware_projection(
    features: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    output_dim: int,
    task_rank: int,
    seed: int,
    label_mode: str = "true",
) -> np.ndarray:
    """Build a label-moment subspace plus a public random orthogonal complement."""

    if not 0 < output_dim <= features.shape[1]:
        raise ValueError("projection_dim must be in [1, input_dim]")
    x = features[indices].astype(np.float64)
    y = targets[indices].astype(np.float64)
    if label_mode == "shuffled":
        # Preserve label marginals and within-row co-occurrence while breaking
        # feature-label pairing. Only the projection-construction subset is
        # permuted, so calibration labels never leak into the fitted subspace.
        permutation = np.random.default_rng(seed + 104729).permutation(len(y))
        y = y[permutation]
    elif label_mode != "true":
        raise ValueError("projection_label_mode must be 'true' or 'shuffled'")
    count = max(len(indices), 1)
    cross = x.T @ y - np.outer(x.sum(axis=0), y.sum(axis=0)) / count
    task_vectors, _, _ = np.linalg.svd(cross, full_matrices=False)
    retained = min(output_dim, task_rank, task_vectors.shape[1])
    task_vectors = task_vectors[:, :retained]
    return _orthonormal_completion(
        task_vectors, features.shape[1], output_dim, seed
    )


def _orthonormal_completion(
    supervised_vectors: np.ndarray,
    input_dim: int,
    output_dim: int,
    seed: int,
) -> np.ndarray:
    """Complete an orthonormal supervised basis with public randomness."""

    retained = supervised_vectors.shape[1]
    if retained == output_dim:
        return supervised_vectors.astype(np.float32)
    rng = np.random.default_rng(seed)
    complement = rng.standard_normal(
        (input_dim, output_dim - retained), dtype=np.float64
    )
    complement -= supervised_vectors @ (supervised_vectors.T @ complement)
    complement, _ = np.linalg.qr(complement, mode="reduced")
    projection = np.concatenate([supervised_vectors, complement], axis=1)
    return projection.astype(np.float32)


def _regularized_inverse_sqrt(
    covariance: np.ndarray, ridge: float
) -> np.ndarray:
    """Return a stable inverse square root with scale-relative ridge."""

    if ridge < 0:
        raise ValueError("CCA ridge values must be non-negative")
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    positive = eigenvalues[eigenvalues > 1e-10]
    scale = float(positive.mean()) if len(positive) else 1.0
    floor = max(scale * 1e-10, 1e-12)
    denominator = np.sqrt(np.maximum(eigenvalues + ridge * scale, floor))
    return (eigenvectors / denominator[None, :]) @ eigenvectors.T


def _cca_projection(
    features: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    output_dim: int,
    task_rank: int,
    seed: int,
    feature_ridge: float = 0.1,
    label_ridge: float = 0.1,
    label_mode: str = "true",
) -> np.ndarray:
    """Build a regularized CCA subspace as a strong supervised baseline.

    Unlike FedSCORE's cross-moment SVD, classical CCA whitens both features
    and labels.  It therefore requires a dense ``D x D`` feature covariance
    in the discovery round and is intentionally reported as a higher-
    communication structured baseline rather than a matched-budget method.
    """

    if not 0 < output_dim <= features.shape[1]:
        raise ValueError("projection_dim must be in [1, input_dim]")
    x = features[indices].astype(np.float64)
    y = targets[indices].astype(np.float64)
    if label_mode == "shuffled":
        permutation = np.random.default_rng(seed + 104729).permutation(len(y))
        y = y[permutation]
    elif label_mode != "true":
        raise ValueError("projection_label_mode must be 'true' or 'shuffled'")
    count = max(len(indices), 1)
    feature_sum = x.sum(axis=0)
    target_sum = y.sum(axis=0)
    feature_covariance = x.T @ x - np.outer(feature_sum, feature_sum) / count
    label_covariance = y.T @ y - np.outer(target_sum, target_sum) / count
    cross = x.T @ y - np.outer(feature_sum, target_sum) / count
    feature_whitener = _regularized_inverse_sqrt(
        feature_covariance, feature_ridge
    )
    label_whitener = _regularized_inverse_sqrt(label_covariance, label_ridge)
    whitened_cross = feature_whitener @ cross @ label_whitener
    whitened_vectors, _, _ = np.linalg.svd(whitened_cross, full_matrices=False)
    retained = min(output_dim, task_rank, whitened_vectors.shape[1])
    canonical_vectors = feature_whitener @ whitened_vectors[:, :retained]
    canonical_vectors, _ = np.linalg.qr(canonical_vectors, mode="reduced")
    return _orthonormal_completion(
        canonical_vectors, features.shape[1], output_dim, seed
    )


def _projection(
    features: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    config: SketchConfig,
) -> np.ndarray:
    if config.projection_mode == "random":
        return _public_projection(
            features.shape[1], config.projection_dim, config.projection_seed
        )
    if config.projection_mode == "task_aware":
        return _task_aware_projection(
            features,
            targets,
            indices,
            config.projection_dim,
            config.task_rank,
            config.projection_seed,
            config.projection_label_mode,
        )
    if config.projection_mode == "cca":
        return _cca_projection(
            features,
            targets,
            indices,
            config.projection_dim,
            config.task_rank,
            config.projection_seed,
            config.cca_feature_ridge,
            config.cca_label_ridge,
            config.projection_label_mode,
        )
    raise ValueError(f"unsupported projection_mode: {config.projection_mode}")


def _accumulate_sketch(
    projected: np.ndarray,
    original_features: np.ndarray,
    targets: np.ndarray,
    pools: list[list[np.ndarray]],
    num_regimes: int,
    preserve_regimes: bool = True,
) -> SketchStatistics:
    dimension, classes = projected.shape[1], targets.shape[1]
    statistics_regimes = num_regimes if preserve_regimes else 1
    gram = np.zeros((statistics_regimes, dimension, dimension), dtype=np.float64)
    cross = np.zeros((statistics_regimes, dimension, classes), dtype=np.float64)
    feature_sum = np.zeros((statistics_regimes, dimension), dtype=np.float64)
    target_sum = np.zeros((statistics_regimes, classes), dtype=np.float64)
    center_sum = np.zeros(
        (statistics_regimes, original_features.shape[1]), dtype=np.float64
    )
    count = np.zeros(statistics_regimes, dtype=np.float64)
    for client in pools:
        for regime, indices in enumerate(client):
            if not len(indices):
                continue
            z = projected[indices].astype(np.float64)
            y = targets[indices].astype(np.float64)
            destination = regime if preserve_regimes else 0
            gram[destination] += z.T @ z
            cross[destination] += z.T @ y
            feature_sum[destination] += z.sum(axis=0)
            target_sum[destination] += y.sum(axis=0)
            center_sum[destination] += original_features[indices].sum(axis=0)
            count[destination] += len(indices)
    centers = center_sum / np.maximum(count[:, None], 1.0)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    return SketchStatistics(gram, cross, feature_sum, target_sum, count, centers)


def _make_system(
    gram: np.ndarray,
    cross: np.ndarray,
    feature_sum: np.ndarray,
    target_sum: np.ndarray,
    count: float,
) -> RidgeSystem:
    safe_count = max(float(count), 1.0)
    mean_feature = feature_sum / safe_count
    mean_target = target_sum / safe_count
    covariance = gram - np.outer(feature_sum, feature_sum) / safe_count
    cross_covariance = cross - np.outer(feature_sum, target_sum) / safe_count
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    positive = eigenvalues[eigenvalues > 1e-10]
    ridge_scale = float(positive.mean()) if len(positive) else 1.0
    return RidgeSystem(
        eigenvalues,
        eigenvectors,
        cross_covariance,
        mean_feature,
        mean_target,
        ridge_scale,
    )


def _systems(
    statistics: SketchStatistics, include_scenes: bool = True
) -> tuple[RidgeSystem, list[RidgeSystem]]:
    global_system = _make_system(
        statistics.gram.sum(axis=0),
        statistics.cross.sum(axis=0),
        statistics.feature_sum.sum(axis=0),
        statistics.target_sum.sum(axis=0),
        statistics.count.sum(),
    )
    # Empty scenes can arise after partial participation.  They do not define
    # a center or a scene-specific estimator and must not receive routing mass.
    active_scene_indices = np.flatnonzero(statistics.count > 0)
    scene_systems = [
        _make_system(
            statistics.gram[index],
            statistics.cross[index],
            statistics.feature_sum[index],
            statistics.target_sum[index],
            statistics.count[index],
        )
        for index in active_scene_indices
    ] if include_scenes else []
    return global_system, scene_systems


def _solve(system: RidgeSystem, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    floor = max(system.ridge_scale * 1e-8, 1e-12)
    denominator = np.maximum(
        system.eigenvalues + ridge * system.ridge_scale, floor
    )
    rotated = system.eigenvectors.T @ system.cross_covariance
    weight = system.eigenvectors @ (rotated / denominator[:, None])
    bias = system.mean_target - system.mean_feature @ weight
    return weight, bias


def _routes(
    features: np.ndarray, centers: np.ndarray, temperature: float
) -> np.ndarray:
    normalized = features / np.maximum(
        np.linalg.norm(features, axis=1, keepdims=True), 1e-8
    )
    similarity = normalized @ centers.T / temperature
    similarity -= similarity.max(axis=1, keepdims=True)
    routes = np.exp(similarity)
    routes /= np.maximum(routes.sum(axis=1, keepdims=True), 1e-12)
    return routes


def _components(
    projected: np.ndarray,
    features: np.ndarray,
    global_head: tuple[np.ndarray, np.ndarray],
    scene_heads: Sequence[tuple[np.ndarray, np.ndarray]],
    centers: np.ndarray,
    reliability: np.ndarray,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    global_weight, global_bias = global_head
    global_scores = projected @ global_weight + global_bias
    if not scene_heads:
        return global_scores, np.zeros_like(global_scores)
    routes = _routes(features, centers, temperature)
    scene_addition = np.zeros_like(global_scores)
    for regime, (weight, bias) in enumerate(scene_heads):
        residual = projected @ (weight - global_weight) + (bias - global_bias)
        scene_addition += (routes[:, regime] * reliability[regime])[:, None] * residual
    return global_scores, scene_addition


def _standardize(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return reference.mean(axis=0), np.maximum(reference.std(axis=0), 1e-8)


def _select(candidates: list[Candidate], tolerance: float) -> Candidate:
    best = max(candidate.calibration_map for candidate in candidates)
    eligible = [
        candidate
        for candidate in candidates
        if candidate.calibration_map >= best - tolerance
    ]
    return min(
        eligible,
        key=lambda item: (
            item.scene_scale,
            item.clip_scale,
            -item.calibration_map,
            -item.ridge,
        ),
    )


def run_fedscore(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    train_logits: np.ndarray | None,
    val_logits: np.ndarray | None,
    config: SketchConfig,
    return_prediction_scores: bool = False,
) -> dict[str, object]:
    """Calibrate on federated train holdouts and evaluate validation once."""

    started = perf_counter()
    if (train_logits is None) != (val_logits is None):
        raise ValueError("train_logits and val_logits must be supplied together")
    with threadpool_limits(limits=1):
        if len(train_features) > 50_000:
            clusterer = MiniBatchKMeans(
                n_clusters=config.num_regimes,
                random_state=config.seed,
                n_init=10,
                batch_size=4096,
                max_no_improvement=20,
                reassignment_ratio=0.01,
            )
        else:
            clusterer = KMeans(
                n_clusters=config.num_regimes,
                random_state=config.seed,
                n_init=10,
            )
        train_regimes = clusterer.fit_predict(train_features).astype(np.int64)
        val_regimes = clusterer.predict(val_features).astype(np.int64)
    pools = _partition_pools(
        train_regimes, config.num_clients, config.num_regimes, config.seed
    )
    pools = _observed_pools(pools, config.stage_offsets, config.num_regimes)
    if not 0 < config.client_fraction <= 1:
        raise ValueError("client_fraction must be in (0, 1]")
    participating_count = max(
        1, int(np.ceil(config.client_fraction * config.num_clients))
    )
    participation_rng = np.random.default_rng(config.seed + 99991)
    participating_clients = np.sort(
        participation_rng.choice(
            config.num_clients, size=participating_count, replace=False
        )
    )
    pools = [pools[int(index)] for index in participating_clients]
    fit_pools, calibration_pools = _split_pools(
        pools, config.calibration_fraction, config.seed
    )
    fit_indices = np.concatenate(
        [values for client in fit_pools for values in client if len(values)]
    )
    projection = _projection(train_features, train_targets, fit_indices, config)
    identity_projection = (
        config.projection_mode == "random"
        and config.projection_dim == train_features.shape[1]
    )
    train_projected = train_features if identity_projection else train_features @ projection
    include_scenes = any(scale != 0 for scale in config.scene_scale_candidates)
    fit_statistics = _accumulate_sketch(
        train_projected,
        train_features,
        train_targets,
        fit_pools,
        config.num_regimes,
        preserve_regimes=include_scenes,
    )
    global_system, scene_systems = _systems(fit_statistics, include_scenes)
    fit_active_scenes = fit_statistics.count > 0
    calibration_indices = []
    for client in calibration_pools:
        chunks = [values for values in client if len(values)]
        if chunks:
            calibration_indices.append(np.concatenate(chunks))
    clip_reference = None
    if train_logits is not None:
        clip_reference = _standardize(train_logits[fit_indices])

    candidates: list[Candidate] = []
    for ridge in config.ridge_candidates:
        global_head = _solve(global_system, ridge)
        scene_heads = [_solve(system, ridge) for system in scene_systems]
        active_counts = fit_statistics.count[fit_active_scenes]
        reliability = active_counts / (
            active_counts + config.scene_shrinkage
        )
        reference_global, reference_scene = _components(
            train_projected[fit_indices],
            train_features[fit_indices],
            global_head,
            scene_heads,
            fit_statistics.centers[fit_active_scenes],
            reliability,
            config.scene_temperature,
        )
        cached_clients = [
            (
                indices,
                _components(
                    train_projected[indices],
                    train_features[indices],
                    global_head,
                    scene_heads,
                    fit_statistics.centers[fit_active_scenes],
                    reliability,
                    config.scene_temperature,
                ),
            )
            for indices in calibration_indices
        ]
        for scene_scale in config.scene_scale_candidates:
            reference = reference_global + scene_scale * reference_scene
            mean, std = _standardize(reference)
            for clip_scale in config.clip_scale_candidates:
                weighted_score = 0.0
                total = 0
                for indices, (global_scores, scene_scores) in cached_clients:
                    scores = (global_scores + scene_scale * scene_scores - mean) / std
                    if train_logits is not None and clip_scale:
                        clip_mean, clip_std = clip_reference
                        scores += clip_scale * (
                            (train_logits[indices] - clip_mean) / clip_std
                        )
                    score = mean_average_precision(train_targets[indices], scores)
                    if np.isfinite(score):
                        weighted_score += len(indices) * score
                        total += len(indices)
                candidates.append(
                    Candidate(
                        ridge,
                        scene_scale,
                        clip_scale,
                        weighted_score / total if total else float("-inf"),
                    )
                )

    selected = _select(candidates, config.calibration_tolerance)
    global_selected = _select(
        [candidate for candidate in candidates if candidate.scene_scale == 0],
        config.calibration_tolerance,
    )

    full_indices = np.concatenate(
        [values for client in pools for values in client if len(values)]
    )
    full_projection = _projection(
        train_features, train_targets, full_indices, config
    )
    train_projected = (
        train_features if identity_projection else train_features @ full_projection
    )
    val_projected = val_features if identity_projection else val_features @ full_projection
    # Recompute sufficient statistics because supervised projections are
    # refit after the calibration choice is frozen.
    full_statistics = _accumulate_sketch(
        train_projected,
        train_features,
        train_targets,
        pools,
        config.num_regimes,
        preserve_regimes=include_scenes,
    )
    full_global_system, full_scene_systems = _systems(
        full_statistics, include_scenes
    )
    full_active_scenes = full_statistics.count > 0

    def evaluate(candidate: Candidate) -> tuple[float, np.ndarray]:
        global_head = _solve(full_global_system, candidate.ridge)
        scene_heads = [
            _solve(system, candidate.ridge) for system in full_scene_systems
        ]
        active_counts = full_statistics.count[full_active_scenes]
        reliability = active_counts / (
            active_counts + config.scene_shrinkage
        )
        train_global, train_scene = _components(
            train_projected[full_indices],
            train_features[full_indices],
            global_head,
            scene_heads,
            full_statistics.centers[full_active_scenes],
            reliability,
            config.scene_temperature,
        )
        mean, std = _standardize(
            train_global + candidate.scene_scale * train_scene
        )
        val_global, val_scene = _components(
            val_projected,
            val_features,
            global_head,
            scene_heads,
            full_statistics.centers[full_active_scenes],
            reliability,
            config.scene_temperature,
        )
        scores = (val_global + candidate.scene_scale * val_scene - mean) / std
        if val_logits is not None and candidate.clip_scale:
            clip_mean, clip_std = _standardize(train_logits[full_indices])
            scores += candidate.clip_scale * ((val_logits - clip_mean) / clip_std)
        return mean_average_precision(val_targets, scores), scores

    global_map, _ = evaluate(global_selected)
    proposed_map, proposed_scores = evaluate(selected)
    active_regimes_per_client = (
        len({int(offset) % config.num_regimes for offset in config.stage_offsets})
        if include_scenes
        else 1
    )
    input_dim = int(train_features.shape[1])
    classes = int(train_targets.shape[1])
    sketch_dim = int(config.projection_dim)
    supervised_projection = config.projection_mode in {"task_aware", "cca"}
    communication = communication_upload_mib(
        input_dim,
        classes,
        sketch_dim,
        participating_count,
        active_regimes_per_client,
        task_aware=supervised_projection,
        full_cca=config.projection_mode == "cca",
    )
    communication_rounds = 2 if supervised_projection else 1
    predicted = proposed_scores >= 0
    truth = val_targets > 0
    true_positive = np.logical_and(predicted, truth).sum(axis=0).astype(np.float64)
    predicted_positive = predicted.sum(axis=0).astype(np.float64)
    actual_positive = truth.sum(axis=0).astype(np.float64)
    per_class_f1 = 2.0 * true_positive / np.maximum(
        predicted_positive + actual_positive, 1.0
    )
    micro_f1 = float(
        2.0 * true_positive.sum()
        / max(predicted_positive.sum() + actual_positive.sum(), 1.0)
    )
    per_regime_map = {}
    for regime in range(config.num_regimes):
        mask = val_regimes == regime
        per_regime_map[f"visual_cluster_{regime}"] = (
            mean_average_precision(val_targets[mask], proposed_scores[mask])
            if np.any(mask)
            else float("nan")
        )
    label_frequency = train_targets[full_indices].sum(axis=0)
    tail, medium, head = np.array_split(np.argsort(label_frequency), 3)

    def group_map(indices: np.ndarray) -> float:
        if not len(indices):
            return float("nan")
        return mean_average_precision(
            val_targets[:, indices], proposed_scores[:, indices]
        )

    per_class_ap = [
        average_precision(val_targets[:, index], proposed_scores[:, index])
        for index in range(val_targets.shape[1])
    ]
    result = {
        "config": config.__dict__,
        "selected": selected.__dict__,
        "independently_selected_global": global_selected.__dict__,
        "results": {
            "fedscore_global": global_map,
            "fedscore": proposed_map,
            "scene_gain": proposed_map - global_map,
            "macro_f1_at_zero": float(per_class_f1.mean()),
            "micro_f1_at_zero": micro_f1,
            "worst_regime_mAP": float(np.nanmin(list(per_regime_map.values()))),
            "per_regime_mAP": per_regime_map,
            "head_mAP": group_map(head),
            "medium_mAP": group_map(medium),
            "tail_mAP": group_map(tail),
            "per_class_average_precision": per_class_ap,
        },
        "protocol": {
            "train_samples": int(len(train_features)),
            "validation_samples": int(len(val_features)),
            "observed_train_samples": int(len(full_indices)),
            "participating_clients": participating_clients.tolist(),
            "participating_client_count": participating_count,
            "validation_labels_used_for_selection": False,
            "train_only_calibration": True,
            "backbone_updated": False,
            "communication_rounds": communication_rounds,
            "communication_accounting": "dense float32 uplink; no raw samples",
            "projection_label_source": (
                "none (public random projection)"
                if config.projection_mode == "random"
                else (
                    "row-shuffled training labels"
                    if config.projection_label_mode == "shuffled"
                    else "true training labels"
                )
            ),
            "projection_discovery_statistics": (
                "none"
                if config.projection_mode == "random"
                else (
                    "centered X^T X, X^T Y, and Y^T Y"
                    if config.projection_mode == "cca"
                    else "centered X^T Y"
                )
            ),
            **communication,
        },
        "diagnostics": {
            "runtime_seconds": perf_counter() - started,
            "candidate_count": len(candidates),
            "train_regime_counts": np.bincount(
                train_regimes, minlength=config.num_regimes
            ).tolist(),
            "val_regime_counts": np.bincount(
                val_regimes, minlength=config.num_regimes
            ).tolist(),
            "active_scene_ids": np.flatnonzero(full_active_scenes).tolist(),
            "top_calibration_candidates": [
                candidate.__dict__
                for candidate in sorted(
                    candidates,
                    key=lambda item: item.calibration_map,
                    reverse=True,
                )[:10]
            ],
        },
    }
    if return_prediction_scores:
        result["prediction_scores"] = proposed_scores
        result["validation_regimes"] = val_regimes
    return result
