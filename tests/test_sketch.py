import numpy as np

from fedh_bcp.sketch import (
    SketchConfig,
    _cca_projection,
    _make_system,
    _public_projection,
    _solve,
    _task_aware_projection,
    byte_matched_random_dimension,
    communication_upload_mib,
    run_fedscore,
)


def test_public_projection_is_deterministic_and_orthogonal():
    first = _public_projection(12, 5, 9)
    second = _public_projection(12, 5, 9)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first.T @ first, np.eye(5), atol=1e-6)


def test_full_public_projection_is_identity():
    np.testing.assert_array_equal(_public_projection(6, 6, 9), np.eye(6))


def test_centered_ridge_matches_direct_solve():
    rng = np.random.default_rng(4)
    features = rng.normal(size=(80, 7))
    targets = rng.normal(size=(80, 3))
    system = _make_system(
        features.T @ features,
        features.T @ targets,
        features.sum(axis=0),
        targets.sum(axis=0),
        len(features),
    )
    ridge = 0.2
    weight, bias = _solve(system, ridge)
    centered_x = features - features.mean(axis=0)
    centered_y = targets - targets.mean(axis=0)
    expected = np.linalg.solve(
        centered_x.T @ centered_x
        + ridge * system.ridge_scale * np.eye(features.shape[1]),
        centered_x.T @ centered_y,
    )
    np.testing.assert_allclose(weight, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        bias, targets.mean(axis=0) - features.mean(axis=0) @ expected
    )


def test_task_aware_projection_contains_cross_covariance_span():
    rng = np.random.default_rng(8)
    features = rng.normal(size=(100, 12)).astype(np.float32)
    targets = rng.normal(size=(100, 3)).astype(np.float32)
    projection = _task_aware_projection(
        features, targets, np.arange(100), 6, 3, 5
    )
    np.testing.assert_allclose(projection.T @ projection, np.eye(6), atol=1e-5)
    centered_x = features - features.mean(axis=0)
    centered_y = targets - targets.mean(axis=0)
    left, _, _ = np.linalg.svd(centered_x.T @ centered_y, full_matrices=False)
    overlap = np.linalg.svd(left[:, :3].T @ projection[:, :3])[1]
    np.testing.assert_allclose(overlap, np.ones(3), atol=1e-5)


def test_top_singular_subspace_maximizes_cross_moment_energy():
    rng = np.random.default_rng(81)
    features = rng.normal(size=(140, 14)).astype(np.float32)
    targets = rng.normal(size=(140, 5)).astype(np.float32)
    dimension = 4
    task = _task_aware_projection(
        features, targets, np.arange(len(features)), dimension, dimension, 5
    )
    random = _public_projection(features.shape[1], dimension, 19)
    centered_x = features.astype(np.float64) - features.mean(axis=0)
    centered_y = targets.astype(np.float64) - targets.mean(axis=0)
    cross = centered_x.T @ centered_y
    task_energy = np.linalg.norm(task.T @ cross, ord="fro") ** 2
    random_energy = np.linalg.norm(random.T @ cross, ord="fro") ** 2
    singular_values = np.linalg.svd(cross, compute_uv=False)
    np.testing.assert_allclose(
        task_energy, np.square(singular_values[:dimension]).sum(), rtol=1e-5
    )
    assert task_energy >= random_energy


def test_regularized_cca_projection_is_orthonormal_and_supervised():
    rng = np.random.default_rng(91)
    samples, input_dim, classes = 500, 16, 3
    latent = rng.normal(size=(samples, classes))
    mixing = rng.normal(size=(classes, input_dim))
    features = (latent @ mixing + 0.3 * rng.normal(size=(samples, input_dim))).astype(
        np.float32
    )
    targets = (latent + 0.2 * rng.normal(size=(samples, classes))).astype(
        np.float32
    )
    projection = _cca_projection(
        features,
        targets,
        np.arange(samples),
        output_dim=6,
        task_rank=3,
        seed=13,
    )
    shuffled = _cca_projection(
        features,
        targets,
        np.arange(samples),
        output_dim=6,
        task_rank=3,
        seed=13,
        label_mode="shuffled",
    )
    np.testing.assert_allclose(projection.T @ projection, np.eye(6), atol=1e-5)
    centered_y = targets - targets.mean(axis=0)
    true_energy = np.linalg.norm(
        (features @ projection[:, :3]).T @ centered_y, ord="fro"
    )
    shuffled_energy = np.linalg.norm(
        (features @ shuffled[:, :3]).T @ centered_y, ord="fro"
    )
    assert true_energy > shuffled_energy


def test_shuffled_projection_breaks_feature_label_dependence():
    rng = np.random.default_rng(18)
    samples, input_dim, classes = 1200, 24, 4
    targets = rng.integers(0, 2, size=(samples, classes)).astype(np.float32)
    directions, _ = np.linalg.qr(rng.normal(size=(input_dim, classes)))
    # Isotropic nuisance variation ensures that an SVD of shuffled-label
    # cross-moments cannot recover the signal span merely from X's support.
    features = targets @ directions.T + 1.0 * rng.normal(
        size=(samples, input_dim)
    )
    features = features.astype(np.float32)
    indices = np.arange(samples)
    true_projection = _task_aware_projection(
        features, targets, indices, classes, classes, 23, "true"
    )
    shuffled_projection = _task_aware_projection(
        features, targets, indices, classes, classes, 23, "shuffled"
    )
    centered_x = features.astype(np.float64) - features.mean(axis=0)
    centered_y = targets.astype(np.float64) - targets.mean(axis=0)
    cross = centered_x.T @ centered_y
    true_energy = np.linalg.norm(true_projection.T @ cross, ord="fro") ** 2
    shuffled_energy = np.linalg.norm(shuffled_projection.T @ cross, ord="fro") ** 2
    assert true_energy > 4.0 * shuffled_energy
    np.testing.assert_allclose(
        shuffled_projection.T @ shuffled_projection, np.eye(classes), atol=1e-5
    )


def test_byte_matched_random_dimensions_use_the_same_accounting():
    expected = {
        (20, 32): 84,
        (20, 64): 102,
        (80, 32): 141,
        (80, 64): 156,
        (21, 32): 86,
        (21, 64): 104,
    }
    for (classes, task_dim), random_dim in expected.items():
        assert (
            byte_matched_random_dimension(1024, classes, task_dim, 8, 3)
            == random_dim
        )
        task_cost = communication_upload_mib(
            1024, classes, task_dim, 8, 3, task_aware=True
        )["total_upload_mib"]
        random_cost = communication_upload_mib(
            1024, classes, random_dim, 8, 3, task_aware=False
        )["total_upload_mib"]
        assert abs(random_cost - task_cost) / task_cost < 0.01


def test_cca_communication_charges_dense_view_covariances():
    common = dict(
        input_dim=12,
        classes=4,
        sketch_dim=5,
        num_clients=3,
        regimes_per_client=2,
        task_aware=True,
    )
    task = communication_upload_mib(**common)
    cca = communication_upload_mib(**common, full_cca=True)
    expected_extra = 4.0 * 3 * (12 * 12 + 4 * 4) / (1024.0**2)
    np.testing.assert_allclose(
        cca["total_upload_mib"] - task["total_upload_mib"], expected_extra
    )


def test_partial_participation_updates_metrics_and_communication():
    rng = np.random.default_rng(12)
    train_features = rng.normal(size=(120, 12)).astype(np.float32)
    validation_features = rng.normal(size=(40, 12)).astype(np.float32)
    weight = rng.normal(size=(12, 4))
    train_targets = (train_features @ weight > 0).astype(np.float32)
    validation_targets = (validation_features @ weight > 0).astype(np.float32)
    common = dict(
        num_clients=4,
        num_regimes=2,
        stage_offsets=(0, 1),
        projection_dim=6,
        projection_mode="task_aware",
        task_rank=4,
        ridge_candidates=(0.1,),
        scene_scale_candidates=(0.0,),
        clip_scale_candidates=(0.0,),
        seed=3,
    )
    full = run_fedscore(
        train_features,
        train_targets,
        validation_features,
        validation_targets,
        None,
        None,
        SketchConfig(**common),
    )
    partial = run_fedscore(
        train_features,
        train_targets,
        validation_features,
        validation_targets,
        None,
        None,
        SketchConfig(**common, client_fraction=0.5),
        return_prediction_scores=True,
    )
    assert full["protocol"]["participating_client_count"] == 4
    assert partial["protocol"]["participating_client_count"] == 2
    np.testing.assert_allclose(
        partial["protocol"]["total_upload_mib"],
        0.5 * full["protocol"]["total_upload_mib"],
    )
    assert partial["prediction_scores"].shape == validation_targets.shape
    assert "worst_regime_mAP" in partial["results"]
    assert len(partial["results"]["per_class_average_precision"]) == 4


def test_partial_participation_excludes_empty_scenes_from_routing():
    rng = np.random.default_rng(91)
    train_features = np.concatenate(
        [
            rng.normal(loc=-3.0, scale=0.1, size=(24, 6)),
            rng.normal(loc=0.0, scale=0.1, size=(24, 6)),
            rng.normal(loc=3.0, scale=0.1, size=(24, 6)),
        ]
    ).astype(np.float32)
    validation_features = rng.normal(size=(18, 6)).astype(np.float32)
    weight = rng.normal(size=(6, 3))
    train_targets = (train_features @ weight > 0).astype(np.float32)
    validation_targets = (validation_features @ weight > 0).astype(np.float32)

    result = run_fedscore(
        train_features,
        train_targets,
        validation_features,
        validation_targets,
        None,
        None,
        SketchConfig(
            num_clients=3,
            num_regimes=3,
            stage_offsets=(0,),
            client_fraction=1 / 3,
            calibration_fraction=0.1,
            projection_dim=3,
            projection_mode="task_aware",
            task_rank=3,
            ridge_candidates=(0.1,),
            scene_scale_candidates=(0.0, 0.5),
            clip_scale_candidates=(0.0,),
            seed=5,
        ),
        return_prediction_scores=True,
    )

    assert len(result["diagnostics"]["active_scene_ids"]) == 1
    assert np.isfinite(result["prediction_scores"]).all()
