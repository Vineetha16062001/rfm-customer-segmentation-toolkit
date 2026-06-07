from __future__ import annotations

import numpy as np
import pandas as pd

from rfm.bench.metrics import aov_spread, davies_bouldin, largest_segment_share, silhouette


def test_largest_segment_share_in_range() -> None:
    lbls = np.array([0, 0, 1, 1, 1, 2])
    s = largest_segment_share(lbls)
    assert 0 < s <= 1


def test_silhouette_on_obvious_clusters() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.2, (60, 2)), rng.normal(5, 0.2, (60, 2))])
    lbls = np.array([0] * 60 + [1] * 60)
    s = silhouette(X, lbls)
    assert s > 0.5


def test_davies_bouldin_finite() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (200, 3))
    lbls = rng.integers(0, 3, 200)
    db = davies_bouldin(X, lbls)
    assert np.isfinite(db)


def test_aov_spread_zero_when_one_cluster() -> None:
    features = pd.DataFrame({"avg_amount": [10.0, 12.0, 11.0], "customer_id": [0, 1, 2]})
    lbls = np.array([0, 0, 0])
    assert aov_spread(features, lbls) == 0.0
