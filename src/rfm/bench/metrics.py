"""Segmentation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score


def silhouette(X: np.ndarray, labels: np.ndarray, sample_size: int = 5000, seed: int = 0) -> float:
    valid = labels >= 0
    if valid.sum() < 50 or len(set(labels[valid].tolist())) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = np.where(valid)[0]
    if len(idx) > sample_size:
        idx = rng.choice(idx, size=sample_size, replace=False)
    return float(silhouette_score(X[idx], labels[idx]))


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    valid = labels >= 0
    if valid.sum() < 50 or len(set(labels[valid].tolist())) < 2:
        return 99.0
    return float(davies_bouldin_score(X[valid], labels[valid]))


def largest_segment_share(labels: np.ndarray) -> float:
    valid = labels[labels >= 0]
    if len(valid) == 0:
        return 1.0
    counts = np.bincount(valid - valid.min()) if valid.min() < 0 else np.bincount(valid)
    return float(counts.max() / len(valid))


def aov_spread(features: pd.DataFrame, labels: np.ndarray) -> float:
    """Spread (max - min) of average order value across segments."""
    df = features.copy()
    df["__cluster"] = labels
    valid = df[df["__cluster"] >= 0]
    by_seg = valid.groupby("__cluster")["avg_amount"].mean()
    if len(by_seg) < 2:
        return 0.0
    return float(by_seg.max() - by_seg.min())


def retention_spread(features: pd.DataFrame, labels: np.ndarray) -> float:
    """Spread of recency across segments (proxy for retention)."""
    df = features.copy()
    df["__cluster"] = labels
    valid = df[df["__cluster"] >= 0]
    by_seg = valid.groupby("__cluster")["recency"].mean()
    if len(by_seg) < 2:
        return 0.0
    return float(by_seg.max() - by_seg.min())
