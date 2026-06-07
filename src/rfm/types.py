"""Types."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SegmenterName(StrEnum):
    QUANTILE_RFM = "quantile_rfm"
    KMEANS_RFM = "kmeans_rfm"
    KMEANS_EXTENDED = "kmeans_extended"
    DBSCAN = "dbscan"


class DataSpec(BaseModel):
    n_customers: int = Field(default=60_000, ge=50)
    n_transactions: int = Field(default=750_000, ge=100)
    n_segments_true: int = Field(default=6, ge=2, le=10)
    horizon_days: int = Field(default=540, ge=90)
    seed: int = 67


class SegmenterResult(BaseModel):
    segmenter: SegmenterName
    n_clusters: int = Field(..., ge=1)
    silhouette: float = Field(..., ge=-1.0, le=1.0)
    davies_bouldin: float = Field(..., ge=0)
    largest_segment_share: float = Field(..., ge=0, le=1)
    aov_spread: float = Field(..., ge=0)
    retention_spread: float = Field(..., ge=0)
    fit_seconds: float = Field(..., ge=0)
