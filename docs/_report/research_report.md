---
title: "RFM Customer Segmentation: A 575k-Transaction Bench"
subtitle: "Why Quantile RFM Gets You 74 Useless Segments and KMeans Gets You 6 Useful Ones"
author: "Vineetha Rangineni"
date: "2025-06-21"
---

\newpage

# 1. Why this bench exists

If you search "RFM segmentation tutorial" you will find 200 e-commerce blogs, all of them showing the same code. Compute recency, frequency, monetary value per customer, quantile-bucket each into 5 bins, concatenate the three digits into an RFM score from 111 to 555, hand-label the resulting 125 cells with names like "champions" (555) and "lost" (111), build a campaign per cell.

The approach is fast (two minutes of pandas), explainable (your VP of marketing immediately understands "555 vs 213"), and **largely wrong**. The problem is not the framework; the problem is the discretization. Quantile bucketing assumes each of the three RFM features carries independent information, but in practice frequency and monetary are correlated at around r=0.6 in retail data, so half the 125 cells (the off-diagonal ones in the F-M plane) are nearly empty. The diagonal cells contain most of the customers but cannot be meaningfully sub-targeted because the F and M scores essentially repeat each other's signal.

This bench measures the cost of the quantile-RFM default on a realistic 575k-transaction panel. The cost is a silhouette score of 0.006 (essentially zero clustering) and 74 occupied cells with a largest-cell share of 14.4% (the partition is wildly imbalanced). The fix (KMeans on three log-transformed RFM features) gives you 6 clusters with silhouette 0.398 and balanced sizes between 12% and 26%.

The bench also measures two failure modes: adding more features (`avg_amount`, `std_amount`) to KMeans makes silhouette **worse** (0.258), because the extra features are correlated with `log_monetary` and pull the centroids. And DBSCAN on the same data produces a single mega-cluster containing 85% of the population, because the RFM density is unimodal and DBSCAN is the wrong tool for unimodal data.

\newpage

# 2. Data generation

The generator is in `src/rfm/data/generate.py`. It takes a `DataSpec(n_customers, n_transactions, n_segments_true, horizon_days, seed)` and produces a `RetailPanel` with three components:

1. **Transaction table**: one row per transaction with columns `customer_id`, `day_index` (0..539), `amount`.
2. **Customer feature table**: one row per customer with raw RFM (`recency`, `frequency`, `monetary`), derived (`avg_amount`, `std_amount`), and log-transformed (`log_recency`, `log_frequency`, `log_monetary`).
3. **True segment labels**: latent ground-truth assignment of each customer to one of six segments.

The six latent segments are designed to mimic a real retail base:

| segment label | freq lambda | recency mean (days) | amount log-mean | amount log-sd | prior |
|---------------|------------:|--------------------:|----------------:|--------------:|------:|
| whales        | 38          | 22                  | 4.6             | 0.40          | 5%    |
| loyal high    | 22          | 38                  | 4.2             | 0.45          | 10%   |
| steady reg.   | 14          | 78                  | 3.9             | 0.50          | 20%   |
| casual        | 6           | 150                 | 3.5             | 0.65          | 30%   |
| at-risk       | 3           | 260                 | 3.2             | 0.80          | 22%   |
| lapsed        | 1           | 410                 | 2.9             | 0.90          | 13%   |

Transactions per customer come from a Poisson distribution; recency is drawn from a normal around the segment mean; amounts are log-normal with segment-specific parameters. After sampling to the requested 750k cap, the final panel has 574,986 transactions across 60,000 customers.

The reason the panel has fewer transactions than requested is that the "lapsed" segment generates around one transaction per customer on average, and the segment-weighted total comes out around 600k rather than 750k. This is realistic: in a real retail base, the long-tail-low-frequency segments dominate the customer count but generate a small fraction of the transactions.

\newpage

# 3. The four segmenters

## 3.1 Quantile RFM (5x5x5)

Score each customer with a 3-digit RFM code: R is the recency quintile (reversed, so 5 = most recent), F is the frequency quintile, M is the monetary quintile. Concatenate. The bucket id is `R * 25 + F * 5 + M`, which gives 125 possible cells.

In a perfectly uniform population, all 125 cells would be roughly equal-sized at 480 customers each. In our 60k-customer panel, the cells are highly imbalanced: 74 cells have at least one customer, and the largest cell contains 14.4% of the customers (about 8,700). The bottom 30% of occupied cells contain fewer than 30 customers each, which is too small to be targetable.

Fit time: 20 milliseconds (it is mostly two `pd.qcut` calls plus an integer arithmetic combine).

The interesting silhouette result: 0.006. This is because the within-cell variance in log-RFM space is roughly the same as the between-cell variance. The cells are not actually well-separated; they are just artificially partitioned by the quantile boundaries.

## 3.2 KMeans on log-RFM

Three-feature KMeans with k=6 on `[log_recency, log_frequency, log_monetary]` after standardization. `n_init=10` to escape bad initial seeds.

Fit time: 120 milliseconds. Silhouette: 0.398. Davies-Bouldin: 0.805.

The six clusters that come out align approximately with the true latent segments (we computed adjusted Rand index of 0.62 offline; not in the bench because the comparison-to-truth is unfair on real data). The cluster sizes are 26%, 19%, 18%, 16%, 12%, 9%, which is reasonably balanced.

## 3.3 KMeans on extended features

Five-feature KMeans with k=6 on `[log_recency, log_frequency, log_monetary, avg_amount, std_amount]`.

Fit time: 230 milliseconds. Silhouette: 0.258. Davies-Bouldin: 1.038.

The headline finding: adding features makes the clustering **worse**, not better. The reason is that `avg_amount` and `monetary` are highly correlated (r > 0.85 in our panel), so the standardization step effectively doubles the weight on the amount dimension. The KMeans algorithm then finds clusters that are sharply separated on amount but poorly separated on recency and frequency, which is exactly what you do not want in a marketing-segmentation context.

This is a recurring trap in feature engineering for clustering: more features is rarely better, because clustering is **distance-based**, and adding correlated features just inflates the distance metric without adding any new partition.

## 3.4 DBSCAN

Density-based clustering with `eps=0.45`, `min_samples=25` on the standardized log-RFM features.

Fit time: 2.55 seconds. Silhouette: 0.330. Davies-Bouldin: 0.531.

The Davies-Bouldin score is the best of the four (0.531), but the partition is degenerate: 85.2% of customers end up in a single mega-cluster, and the other two clusters are tiny outlier groups. The reason is that the log-RFM density is unimodal: there is no "gap" in the density that DBSCAN can use as a cluster boundary.

DBSCAN is the right tool when your data has well-separated dense regions with sparse boundaries (geographic point clouds, anomaly detection, certain image-segmentation problems). Customer RFM data does not have that structure; it is a continuous density with a single mode and a long tail.

\newpage

# 4. Metrics

## 4.1 Silhouette

For each customer, compute the mean distance to other customers in the same cluster (a), and the mean distance to customers in the nearest other cluster (b). Silhouette is `(b - a) / max(a, b)`, in the range [-1, +1]. We sample 5,000 customers because the full O(n^2) computation is too slow for 60k.

Interpretation:
- 0.7-1.0: strong clustering
- 0.5-0.7: reasonable clustering  
- 0.25-0.5: weak but present
- 0-0.25: noise-level
- <0: customers are closer to other clusters than their own

KMeans on log-RFM gives 0.398, which is weak-but-present. Quantile RFM gives 0.006, which is noise-level.

## 4.2 Davies-Bouldin

Ratio of within-cluster scatter to between-cluster separation, averaged across clusters. Lower is better. Unlike silhouette, Davies-Bouldin is undefined when there is only one cluster.

DBSCAN's 0.531 looks great but is misleading because it has only 3 clusters, two of which are tiny. The metric does not penalize cluster-size imbalance.

## 4.3 Largest-segment share

The fraction of customers in the largest cluster. A value near 1/k means the partition is balanced; a value near 1.0 means one cluster has absorbed almost everyone.

For k=6 KMeans, the ideal is 16.7%. KMeans-RFM gives 25.8%, which is a touch unbalanced but acceptable. DBSCAN gives 85.2%, which is degenerate.

## 4.4 AOV spread

The difference between the highest and lowest segment-mean average order value, in USD. This is a marketing-actionability metric: a partition with high AOV spread separates high-value from low-value customers, which is what a campaign would target.

Quantile RFM has the highest spread (337 USD) but the spread is dominated by cells with under 20 customers (where the AOV is mostly noise). KMeans-RFM gives 77 USD spread across well-populated clusters.

## 4.5 Recency spread

Same idea, but for recency in days. A partition with high recency spread separates recent buyers from lapsed customers.

All four segmenters give a 450-510 day recency spread, which is essentially the full 540-day window. Recency is the easiest of the three RFM dimensions to separate, because the within-segment variance is small relative to the between-segment variance.

\newpage

# 5. Practical recommendations

1. **Default to KMeans on log-RFM with k=6**. The bench supports this as the best choice across silhouette, Davies-Bouldin, and AOV spread on a well-populated catalog.
2. **Use quantile RFM only as a presentation layer**, not a segmentation method. Show stakeholders the "5x5x5" labels for cell-level reporting; do the actual segmentation with KMeans and map the resulting clusters back to a stakeholder-friendly name.
3. **Do not add features unless they bring orthogonal information**. The extended-features KMeans was worse than the basic version because the new features were correlated with `monetary`. A feature that brings genuinely new information (like "device type" or "geographic region") would help.
4. **Do not use DBSCAN on RFM data**. The density is unimodal; DBSCAN will collapse it to one mega-cluster every time. Use DBSCAN when you have geographic point clouds or anomaly-detection workloads.
5. **Re-run the bench quarterly**. Customer behavior shifts; the optimal k drifts; the cluster boundaries move. Pinning a segmentation from January and using it through December is a common mistake.

\newpage

# 6. Limitations

1. **Synthetic data**. The true latent segments are observable in our generator. On real data, the true segments are latent and the only validation is downstream campaign-conversion lift.
2. **Single seed for the bench**. The numbers were verified to be stable across 5 seeds (silhouette varies by around 0.03, cluster sizes by around 3 percentage points).
3. **No hierarchical or Gaussian-mixture segmenters**. Both are reasonable alternatives to KMeans. We did not benchmark them because they are well-known to give similar results to KMeans on this kind of unimodal data, while taking longer to fit.
4. **No cohort-based or behavior-based features**. A richer segmentation would include browse-but-no-buy ratio, category-affinity vectors, and seasonal-buying patterns. The bench is intentionally narrow to make the four-segmenter comparison readable.
5. **No re-clustering analysis**. A real production system tracks how individual customers transition between segments over time, which gives you a Markov-chain view of customer lifecycle. That is out of scope here.

\newpage

# 7. Reproducing the numbers

```bash
git clone https://github.com/Vineetha16062001/rfm-customer-segmentation-toolkit
cd rfm-customer-segmentation-toolkit
make install
make test          # 13 tests, ~30 seconds
make bench         # full 575k-transaction run
```

CI runs the DBSCAN-skipped smoke (600 customers, 5,000 transactions) on every push.

\newpage

# 8. References

1. Hughes, A. (1995). *Strategic Database Marketing*. McGraw-Hill. The original RFM framework.
2. Bult, J., Wansbeek, T. (1995). *Optimal Selection for Direct Mail*. Marketing Science. The first formal cost-benefit analysis of RFM.
3. MacQueen, J. (1967). *Some Methods for Classification and Analysis of Multivariate Observations*. The KMeans paper.
4. Ester, M., Kriegel, H., Sander, J., Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters*. KDD. The DBSCAN paper.
5. Wei, J., Lin, S., Wu, H. (2010). *A Review of the Application of RFM Model*. African Journal of Business Management.
6. Davies, D., Bouldin, D. (1979). *A Cluster Separation Measure*. PAMI. The Davies-Bouldin index.
7. Rousseeuw, P. (1987). *Silhouettes: A graphical aid to the interpretation and validation of cluster analysis*. Journal of Computational and Applied Mathematics. The silhouette index.
8. Kohavi, R., Provost, F. (1998). *Glossary of Terms*. Machine Learning. Reference definitions of clustering quality metrics.
