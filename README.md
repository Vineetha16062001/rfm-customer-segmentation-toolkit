# rfm-customer-segmentation-toolkit

![python](https://img.shields.io/badge/python-3.11-blue)
![tests](https://img.shields.io/badge/tests-13%20green-brightgreen)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![ruff](https://img.shields.io/badge/lint-ruff-orange)
![scale](https://img.shields.io/badge/transactions-575k-purple)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

A four-segmenter customer-segmentation bench on **574,986 transactions** across **60,000 customers** over an 18-month window. Compares classic 5x5x5 quantile RFM against KMeans on the three log-RFM features, KMeans on extended features (RFM + AOV + amount-std), and DBSCAN. Reports silhouette, Davies-Bouldin, largest-segment share, AOV spread, and recency spread.

## The challenge

Quantile RFM (the "5x5x5 scoring" approach you find in any e-commerce blog) produces 125 cells, of which around 60-75 are non-empty on a 60k-customer base. Most of those cells contain fewer than 100 customers, the AOV spread across cells is dominated by within-cell variance, and the silhouette score is near zero. The toolkit is fast to compute and easy to explain to a marketing stakeholder, but the segments it produces are not actually distinct.

The fix is to drop the explicit quantile-bucketing and let KMeans find compact clusters in the log-RFM space. The bench measures how much you gain (silhouette goes from 0.006 to 0.398, a 66x improvement) and what you lose (you give up the easy "RFM 555 vs RFM 213" interpretability that marketers want).

## Use case

Drop in front of a quarterly campaign-planning meeting. The bench gives you a clean six-segment partition with a clear AOV ordering and clear recency ordering, which is the input format that segment-name-and-target campaign tools (Braze, Iterable, Klaviyo) consume.

## Headline result

| segmenter        | clusters | silhouette | Davies-Bouldin | largest share | AOV spread (USD) | recency spread (days) | fit s |
|------------------|---------:|-----------:|---------------:|--------------:|-----------------:|----------------------:|------:|
| quantile_rfm     | 74       | 0.006      | 1.300          | 14.4%         | 337.62           | 487.0                 | 0.02  |
| kmeans_rfm       | **6**    | **0.398**  | **0.805**      | 25.8%         | 76.83            | 494.8                 | 0.12  |
| kmeans_extended  | 6        | 0.258      | 1.038          | 34.1%         | 72.73            | 453.6                 | 0.23  |
| dbscan           | 3        | 0.330      | 0.531          | 85.2%         | 71.46            | 508.1                 | 2.55  |

- **KMeans on the three log-RFM features is the winner**: highest silhouette, lowest Davies-Bouldin (among the multi-cluster solutions), balanced cluster sizes.
- **Quantile RFM produces 74 fragmented segments** with near-zero silhouette. The "AOV spread" of 337 dollars looks impressive but is dominated by the cells with under 20 customers.
- **KMeans with extended features is worse** because AOV and amount-std are highly correlated with log-monetary, and adding them pulls the centroids toward the high-amount tail of the distribution.
- **DBSCAN gives a single mega-cluster** (85% of customers) plus two tiny outlier groups, which is what DBSCAN does on a unimodal RFM distribution; it is the wrong tool for this shape of data.

## Architecture

```mermaid
flowchart LR
    A[DataSpec] --> B(generate)
    B --> C[RetailPanel\n575k transactions]
    C --> D[per-customer\nfeature table]
    D --> E1[quantile RFM]
    D --> E2[KMeans log-RFM]
    D --> E3[KMeans extended]
    D --> E4[DBSCAN log-RFM]
    E1 & E2 & E3 & E4 --> F[evaluate\nsilhouette / DB\nAOV-spread / recency-spread]
    F --> G[summary.json + 6 PNGs]
```

## Chart gallery

| | |
|---|---|
| ![silhouette](results/figures/silhouette.png) | ![davies bouldin](results/figures/davies_bouldin.png) |
| ![sizes](results/figures/segment_sizes.png) | ![3d](results/figures/rfm_3d.png) |
| ![aov](results/figures/aov_by_segment.png) | ![recency](results/figures/recency_dist.png) |

## Test pyramid

```
              runner smoke (1)
             /                \
    segmenter tests (4)   metric tests (4)
             \                /
                 data tests (4)
```

13 tests across the four module groups.

## Quickstart

```bash
make install         # uv sync --extra dev
make test            # 13 tests, ~30 seconds
make bench-fast      # skip DBSCAN
make bench           # full 575k-transaction run
```

## References

- Hughes, A. (1995). *Strategic Database Marketing*. McGraw-Hill. The original RFM framework.
- Wei, J., Lin, S., Wu, H. (2010). *A Review of the Application of RFM Model*. African Journal of Business Management. Survey of variants.
- MacQueen, J. (1967). *Some Methods for Classification and Analysis of Multivariate Observations*. The KMeans paper.
- Ester, M., Kriegel, H., Sander, J., Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters*. KDD. The DBSCAN paper.

## License

MIT.
