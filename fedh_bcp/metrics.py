"""Dependency-light multi-label metrics."""

from __future__ import annotations

import numpy as np


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    truth = y_true[order].astype(np.float64)
    positives = truth.sum()
    if positives <= 0:
        return float("nan")
    precision = np.cumsum(truth) / (np.arange(len(truth)) + 1.0)
    return float((precision * truth).sum() / positives)


def mean_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if y_true.shape != scores.shape or y_true.ndim != 2:
        raise ValueError("y_true and scores must be matching [samples, classes] arrays")
    per_class = [average_precision(y_true[:, k], scores[:, k]) for k in range(y_true.shape[1])]
    valid = np.asarray([value for value in per_class if np.isfinite(value)])
    return float(valid.mean()) if len(valid) else float("nan")
