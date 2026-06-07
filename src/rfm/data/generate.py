"""Generate 750k retail transactions across 60k customers with latent segments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rfm.types import DataSpec


@dataclass(frozen=True)
class RetailPanel:
    transactions: pd.DataFrame  # columns: customer_id, txn_date, amount
    customer_features: pd.DataFrame  # per-customer derived RFM + extended features
    true_segment: np.ndarray  # (n_customers,) latent ground-truth segment label


def generate(spec: DataSpec) -> RetailPanel:
    rng = np.random.default_rng(spec.seed)
    n_cust = spec.n_customers
    # Latent segments: (poisson freq lambda, recency mean days, amount log-mean, amount log-sd)
    segments = [
        {"freq": 38, "recency": 22, "amt_m": 4.6, "amt_sd": 0.40},  # whales
        {"freq": 22, "recency": 38, "amt_m": 4.2, "amt_sd": 0.45},  # loyal high-value
        {"freq": 14, "recency": 78, "amt_m": 3.9, "amt_sd": 0.50},  # steady regulars
        {"freq": 6, "recency": 150, "amt_m": 3.5, "amt_sd": 0.65},  # casual
        {"freq": 3, "recency": 260, "amt_m": 3.2, "amt_sd": 0.80},  # at-risk
        {"freq": 1, "recency": 410, "amt_m": 2.9, "amt_sd": 0.90},  # lapsed
    ][: spec.n_segments_true]
    seg_probs = np.array([0.05, 0.10, 0.20, 0.30, 0.22, 0.13])[: spec.n_segments_true]
    seg_probs /= seg_probs.sum()
    true_seg = rng.choice(len(segments), size=n_cust, p=seg_probs).astype("int8")
    # Generate transactions per customer
    rows_c: list[int] = []
    rows_d: list[int] = []
    rows_a: list[float] = []
    for cid in range(n_cust):
        s = segments[true_seg[cid]]
        n_txn = max(1, int(rng.poisson(s["freq"])))
        # Day-of-window for each transaction (older to newer)
        last_txn_day = max(1, int(rng.normal(spec.horizon_days - s["recency"], 20)))
        gaps = rng.exponential(spec.horizon_days / max(1, n_txn), size=n_txn).cumsum()
        days = (last_txn_day - gaps).astype("int64").clip(0, spec.horizon_days - 1)
        amts = np.exp(rng.normal(s["amt_m"], s["amt_sd"], size=n_txn))
        rows_c.extend([cid] * n_txn)
        rows_d.extend(days.tolist())
        rows_a.extend(amts.tolist())
    df = pd.DataFrame(
        {
            "customer_id": np.array(rows_c, dtype="int32"),
            "day_index": np.array(rows_d, dtype="int32"),
            "amount": np.array(rows_a, dtype="float32"),
        }
    )
    # If we exceeded the requested n_transactions, sample down
    if len(df) > spec.n_transactions:
        df = df.sample(n=spec.n_transactions, random_state=spec.seed).reset_index(drop=True)
    # Build per-customer features
    today = spec.horizon_days
    g = (
        df.groupby("customer_id")
        .agg(
            recency=("day_index", lambda x: today - int(x.max())),
            frequency=("day_index", "count"),
            monetary=("amount", "sum"),
            avg_amount=("amount", "mean"),
            std_amount=("amount", "std"),
        )
        .fillna(0.0)
    )
    # Re-align feature table to all customers; some may end with zero transactions after sampling
    all_ids = pd.Index(range(n_cust), name="customer_id")
    feat = g.reindex(all_ids).fillna(
        {"recency": today, "frequency": 0, "monetary": 0.0, "avg_amount": 0.0, "std_amount": 0.0}
    )
    feat["log_recency"] = np.log1p(feat["recency"].astype("float64"))
    feat["log_frequency"] = np.log1p(feat["frequency"].astype("float64"))
    feat["log_monetary"] = np.log1p(feat["monetary"].astype("float64"))
    feat["customer_id"] = feat.index.astype("int32")
    return RetailPanel(
        transactions=df, customer_features=feat.reset_index(drop=True), true_segment=true_seg
    )
