"""End-to-end runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rfm.bench.metrics import (
    aov_spread,
    davies_bouldin,
    largest_segment_share,
    retention_spread,
    silhouette,
)
from rfm.data.generate import generate
from rfm.models.segmenters import fit_dbscan, fit_kmeans_extended, fit_kmeans_rfm, fit_quantile_rfm
from rfm.types import DataSpec, SegmenterName, SegmenterResult
from rfm.viz.charts import (
    aov_by_segment_bars,
    davies_bouldin_bars,
    recency_distribution_by_segment,
    rfm_3d_scatter,
    segment_size_distribution,
    silhouette_bars,
)


def run(
    out_dir: Path,
    n_customers: int = 60_000,
    n_transactions: int = 750_000,
    k: int = 6,
    skip_dbscan: bool = False,
    seed: int = 67,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = Path("results/figures")
    spec = DataSpec(n_customers=n_customers, n_transactions=n_transactions, seed=seed)
    panel = generate(spec)
    features = panel.customer_features
    rfm_X = features[["log_recency", "log_frequency", "log_monetary"]].to_numpy()
    ext_X = features[
        ["log_recency", "log_frequency", "log_monetary", "avg_amount", "std_amount"]
    ].to_numpy()
    rows: list[SegmenterResult] = []
    labels_dict: dict[str, np.ndarray] = {}

    # quantile RFM
    lbl_q, fit_s = fit_quantile_rfm(features, n_bins=5)
    labels_dict["quantile_rfm"] = lbl_q
    rows.append(
        SegmenterResult(
            segmenter=SegmenterName.QUANTILE_RFM,
            n_clusters=len(set(lbl_q.tolist())),
            silhouette=silhouette(rfm_X, lbl_q),
            davies_bouldin=davies_bouldin(rfm_X, lbl_q),
            largest_segment_share=largest_segment_share(lbl_q),
            aov_spread=aov_spread(features, lbl_q),
            retention_spread=retention_spread(features, lbl_q),
            fit_seconds=fit_s,
        )
    )

    # kmeans RFM
    lbl_k, fit_s = fit_kmeans_rfm(features, k=k, seed=seed)
    labels_dict["kmeans_rfm"] = lbl_k
    rows.append(
        SegmenterResult(
            segmenter=SegmenterName.KMEANS_RFM,
            n_clusters=len(set(lbl_k.tolist())),
            silhouette=silhouette(rfm_X, lbl_k),
            davies_bouldin=davies_bouldin(rfm_X, lbl_k),
            largest_segment_share=largest_segment_share(lbl_k),
            aov_spread=aov_spread(features, lbl_k),
            retention_spread=retention_spread(features, lbl_k),
            fit_seconds=fit_s,
        )
    )

    # kmeans extended
    lbl_e, fit_s = fit_kmeans_extended(features, k=k, seed=seed)
    labels_dict["kmeans_extended"] = lbl_e
    rows.append(
        SegmenterResult(
            segmenter=SegmenterName.KMEANS_EXTENDED,
            n_clusters=len(set(lbl_e.tolist())),
            silhouette=silhouette(ext_X, lbl_e),
            davies_bouldin=davies_bouldin(ext_X, lbl_e),
            largest_segment_share=largest_segment_share(lbl_e),
            aov_spread=aov_spread(features, lbl_e),
            retention_spread=retention_spread(features, lbl_e),
            fit_seconds=fit_s,
        )
    )

    # DBSCAN
    if not skip_dbscan:
        lbl_d, fit_s = fit_dbscan(features, eps=0.45, min_samples=25)
        labels_dict["dbscan"] = lbl_d
        rows.append(
            SegmenterResult(
                segmenter=SegmenterName.DBSCAN,
                n_clusters=len({x for x in lbl_d.tolist() if x >= 0}),
                silhouette=silhouette(rfm_X, lbl_d),
                davies_bouldin=davies_bouldin(rfm_X, lbl_d),
                largest_segment_share=largest_segment_share(lbl_d),
                aov_spread=aov_spread(features, lbl_d),
                retention_spread=retention_spread(features, lbl_d),
                fit_seconds=fit_s,
            )
        )

    silhouette_bars(rows, figs / "silhouette.png")
    davies_bouldin_bars(rows, figs / "davies_bouldin.png")
    segment_size_distribution(labels_dict, figs / "segment_sizes.png")
    rfm_3d_scatter(features, labels_dict["kmeans_extended"], figs / "rfm_3d.png")
    aov_by_segment_bars(features, labels_dict["kmeans_extended"], figs / "aov_by_segment.png")
    recency_distribution_by_segment(
        features, labels_dict["kmeans_extended"], figs / "recency_dist.png"
    )

    summary: dict[str, object] = {
        "n_customers": len(features),
        "n_transactions": len(panel.transactions),
        "n_true_segments": len(set(panel.true_segment.tolist())),
        "results": [r.model_dump() for r in rows],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
