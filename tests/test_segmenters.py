from __future__ import annotations

import numpy as np

from rfm.data.generate import generate
from rfm.models.segmenters import fit_dbscan, fit_kmeans_extended, fit_kmeans_rfm, fit_quantile_rfm
from rfm.types import DataSpec


def _data():
    return generate(DataSpec(n_customers=400, n_transactions=4000, seed=5))


def test_quantile_rfm_shape() -> None:
    p = _data()
    lbl, _ = fit_quantile_rfm(p.customer_features, n_bins=5)
    assert lbl.shape == (400,)
    assert lbl.min() >= 0


def test_kmeans_rfm_shape() -> None:
    p = _data()
    lbl, _ = fit_kmeans_rfm(p.customer_features, k=5)
    assert lbl.shape == (400,)
    assert len(set(lbl.tolist())) == 5


def test_kmeans_extended_shape() -> None:
    p = _data()
    lbl, _ = fit_kmeans_extended(p.customer_features, k=5)
    assert lbl.shape == (400,)


def test_dbscan_returns_labels() -> None:
    p = _data()
    lbl, _ = fit_dbscan(p.customer_features, eps=0.5, min_samples=10)
    assert lbl.shape == (400,)
    # may have noise (-1); just sanity check ndarray
    assert isinstance(lbl, np.ndarray)
