from __future__ import annotations

import pytest

from rfm.data.generate import generate
from rfm.types import DataSpec


@pytest.mark.parametrize("seed", [11, 23])
def test_deterministic(seed: int) -> None:
    a = generate(DataSpec(n_customers=200, n_transactions=2000, seed=seed))
    b = generate(DataSpec(n_customers=200, n_transactions=2000, seed=seed))
    assert (a.true_segment == b.true_segment).all()


def test_features_have_expected_columns() -> None:
    p = generate(DataSpec(n_customers=200, n_transactions=2000))
    for col in ["recency", "frequency", "monetary", "avg_amount", "log_recency"]:
        assert col in p.customer_features.columns


def test_features_one_row_per_customer() -> None:
    p = generate(DataSpec(n_customers=300, n_transactions=3000))
    assert len(p.customer_features) == 300
