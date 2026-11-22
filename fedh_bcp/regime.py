"""Client assignment, scene visibility and calibration holdouts."""

from typing import Sequence

import numpy as np


def _partition_pools(
    regimes: np.ndarray, num_clients: int, num_regimes: int, seed: int
) -> list[list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    pools: list[list[list[int]]] = [
        [[] for _ in range(num_regimes)] for _ in range(num_clients)
    ]
    for regime in range(num_regimes):
        indices = np.flatnonzero(regimes == regime)
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            pools[offset % num_clients][regime].append(int(index))
    return [
        [np.asarray(values, dtype=np.int64) for values in client]
        for client in pools
    ]


def _observed_pools(
    pools: list[list[np.ndarray]], offsets: Sequence[int], num_regimes: int
) -> list[list[np.ndarray]]:
    result = []
    for client_id, client in enumerate(pools):
        observed = {(client_id + int(offset)) % num_regimes for offset in offsets}
        result.append(
            [
                values if regime in observed else np.empty(0, dtype=np.int64)
                for regime, values in enumerate(client)
            ]
        )
    return result


def _split_pools(
    pools: list[list[np.ndarray]], fraction: float, seed: int
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    rng = np.random.default_rng(seed + 104729)
    fit: list[list[np.ndarray]] = []
    calibration: list[list[np.ndarray]] = []
    for client in pools:
        fit_client, calibration_client = [], []
        for indices in client:
            shuffled = rng.permutation(indices)
            count = 0
            if len(shuffled) > 1:
                count = max(1, int(round(fraction * len(shuffled))))
                count = min(count, len(shuffled) - 1)
            calibration_client.append(shuffled[:count])
            fit_client.append(shuffled[count:])
        fit.append(fit_client)
        calibration.append(calibration_client)
    return fit, calibration
