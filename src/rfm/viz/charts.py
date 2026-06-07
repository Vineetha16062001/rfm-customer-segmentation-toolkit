"""Six chart families."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rfm.types import SegmenterResult


def _save(fig: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def silhouette_bars(rows: list[SegmenterResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        [r.segmenter.value for r in rows],
        [r.silhouette for r in rows],
        color=["#7B2D26", "#A45D3A", "#F4845F", "#9CB380"],
    )
    ax.set_ylabel("silhouette score")
    ax.set_title("Cluster cohesion by segmenter")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def davies_bouldin_bars(rows: list[SegmenterResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([r.segmenter.value for r in rows], [r.davies_bouldin for r in rows], color="#F4845F")
    ax.set_ylabel("Davies-Bouldin index (lower = better)")
    ax.set_title("Inter-cluster separation by segmenter")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def segment_size_distribution(labels_dict: dict[str, np.ndarray], out: Path) -> Path:
    fig, axes = plt.subplots(1, len(labels_dict), figsize=(4 * len(labels_dict), 4), sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    palette = plt.get_cmap("Set2")
    for ax, (name, lbls) in zip(axes, labels_dict.items(), strict=True):
        valid = lbls[lbls >= 0]
        if len(valid) == 0:
            ax.text(0.5, 0.5, "no clusters", ha="center")
            continue
        cnts = pd.Series(valid).value_counts().sort_index()
        ax.bar(cnts.index.astype(str), cnts.values, color=palette(0))
        ax.set_title(name)
        ax.set_xlabel("cluster id")
        plt.setp(ax.get_xticklabels(), rotation=45)
    axes[0].set_ylabel("# customers")
    return _save(fig, out)


def rfm_3d_scatter(features: pd.DataFrame, labels: np.ndarray, out: Path) -> Path:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    valid = labels >= 0
    palette = plt.get_cmap("tab10")
    for cl in sorted(set(labels[valid].tolist())):
        m = labels == cl
        ax.scatter(
            features["log_recency"][m],
            features["log_frequency"][m],
            features["log_monetary"][m],
            s=4,
            alpha=0.4,
            color=palette(cl % 10),
            label=f"c{cl}",
        )
    ax.set_xlabel("log_recency")
    ax.set_ylabel("log_frequency")
    ax.set_zlabel("log_monetary")
    ax.set_title("KMeans-extended segments in RFM space")
    return _save(fig, out)


def aov_by_segment_bars(features: pd.DataFrame, labels: np.ndarray, out: Path) -> Path:
    df = features.copy()
    df["__cl"] = labels
    valid = df[df["__cl"] >= 0]
    by_seg = valid.groupby("__cl").agg(aov=("avg_amount", "mean"), n=("customer_id", "count"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(by_seg.index.astype(str), by_seg["aov"], color="#9CB380")
    ax.set_xlabel("cluster id")
    ax.set_ylabel("avg order value (USD)")
    ax.set_title("Avg order value by KMeans-extended segment")
    return _save(fig, out)


def recency_distribution_by_segment(features: pd.DataFrame, labels: np.ndarray, out: Path) -> Path:
    df = features.copy()
    df["__cl"] = labels
    valid = df[df["__cl"] >= 0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = plt.get_cmap("plasma")
    n = max(1, valid["__cl"].nunique())
    for i, (cl, g) in enumerate(valid.groupby("__cl")):
        ax.hist(g["recency"], bins=30, alpha=0.5, label=f"c{cl}", color=palette(i / n))
    ax.set_xlabel("recency (days)")
    ax.set_ylabel("# customers")
    ax.set_title("Recency distribution by KMeans-extended segment")
    ax.legend()
    return _save(fig, out)
