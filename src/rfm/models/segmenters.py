"""Segmenter implementations."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler


def fit_quantile_rfm(features: pd.DataFrame, n_bins: int = 5) -> tuple[np.ndarray, float]:
    """Classic 5x5x5 quantile RFM scoring; cluster label is the 3-digit RFM bucket."""
    t = time.perf_counter()
    r = features["recency"].to_numpy()
    f = features["frequency"].to_numpy()
    m = features["monetary"].to_numpy()
    # Recency: low is good (reverse the quantile)
    r_score = (n_bins - 1) - pd.qcut(r, q=n_bins, labels=False, duplicates="drop")
    f_score = pd.qcut(f.argsort().argsort(), q=n_bins, labels=False, duplicates="drop")
    m_score = pd.qcut(m.argsort().argsort(), q=n_bins, labels=False, duplicates="drop")
    rfm = (r_score * (n_bins * n_bins) + f_score * n_bins + m_score).astype("int32")
    return rfm.to_numpy() if hasattr(rfm, "to_numpy") else np.asarray(rfm), time.perf_counter() - t


def fit_kmeans_rfm(features: pd.DataFrame, k: int = 6, seed: int = 7) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    X = features[["log_recency", "log_frequency", "log_monetary"]].to_numpy()
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xs)
    labels: np.ndarray = km.labels_.astype("int32")
    return labels, time.perf_counter() - t


def fit_kmeans_extended(
    features: pd.DataFrame, k: int = 6, seed: int = 7
) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    cols = ["log_recency", "log_frequency", "log_monetary", "avg_amount", "std_amount"]
    X = features[cols].to_numpy()
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xs)
    labels: np.ndarray = km.labels_.astype("int32")
    return labels, time.perf_counter() - t


def fit_dbscan(
    features: pd.DataFrame, eps: float = 0.45, min_samples: int = 25
) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    X = features[["log_recency", "log_frequency", "log_monetary"]].to_numpy()
    Xs = StandardScaler().fit_transform(X)
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(Xs)
    labels: np.ndarray = db.labels_.astype("int32")
    return labels, time.perf_counter() - t
