# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## 1. Customer Segmentation (K-Means)

K-Means was run on the four standardised behavioural columns of `customers.csv`
(`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) for
K = 2 to 7 with `n_init=10` and `random_state=42`. WCSS and the Dunn index
(minimum inter-cluster distance divided by maximum intra-cluster distance) were
computed for each K.

| K | WCSS | Dunn |
|---:|---:|---:|
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

**Chosen K = 3.** The WCSS elbow is sharpest between K = 2 and K = 3 (a drop from
3587.04 to 900.64), after which gains flatten. The Dunn index peaks decisively at
K = 3 (0.3342 versus at most 0.1740 for every other K), confirming well-separated
clusters. K = 3 also matches the three latent behavioural segments built into the
customer generator.

### Segment Profiles (unscaled means)

| segment | monthly_orders | avg_order_value_inr | promo_share | late_night_share | size |
|---:|---:|---:|---:|---:|---:|
| 0 | 5.08 | 647.27 | 0.15 | 0.40 | 338 |
| 1 | 3.06 | 280.62 | 0.10 | 0.05 | 842 |
| 2 | 9.01 | 421.31 | 0.45 | 0.10 | 620 |

### Segment Names and Recommended Actions

| Segment | Business name | Recommended action |
|---:|---|---|
| 0 | Late-night high-value | Premium late-night bundles and loyalty perks to grow frequency without discounting |
| 1 | Casual low-value | Entry-level combo promotions to lift order frequency |
| 2 | Frequent promo-driven | Capped personalised promos and loyalty rewards to protect margin |

## 2. PCA on Standardised Features

| Component | Explained variance ratio |
|---|---:|
| PC1 | 0.5341 |
| PC2 | 0.4046 |
| PC3 | 0.0337 |
| PC4 | 0.0276 |

The explained-variance ratios sum to 1.0000. **3 components** are needed to retain
at least 95% of the variance.

| Segment | PC1 centroid | PC2 centroid |
|---:|---:|---:|
| 0 | 1.434 | 2.230 |
| 1 | -1.511 | 0.040 |
| 2 | 1.270 | -1.270 |

**PCA limitation:** PCA is linear and assumes orthogonal components, so correlated
behaviours (such as promo share and late-night share) can be blended into one axis
and partially obscure the true cluster structure in the projected space.

## 3. Anomaly Detection (three methods)

The cleaned orders (Part A training and test together, with missing numeric values
imputed by the median) were flagged with three detectors and scored against
`anomaly_truth.csv` (120 injected abnormal baskets).

| method | flagged | TP | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|
| z-score (\|z\|>3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR (1.5x) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| IsolationForest (0.01) | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |

### Isolation Forest contamination sensitivity

| contamination | flagged | TP | precision | recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment recommendation:** I would deploy the Isolation Forest at
contamination 0.01. On this synthetic data the z-score rule achieves F1 = 1.0000
because the injected anomalies are extreme by construction (25–39 items,
INR 14,000–40,000) and no normal order reaches that range; however, a z-score rule
relies on the mean and standard deviation, and those statistics are heavily
inflated by strong right skew and extreme values (Part A confirms strong right
skew in `order_value_inr`). On real data with many extreme baskets those
statistics would be masked and moderate anomalies would be missed. Isolation
Forest is multivariate, distribution-free, and reaches F1 = 0.9833 here with
stable behaviour across contamination settings.

## 4. Item-Based Collaborative Filtering

- Matrix sparsity: **0.9178** (19,694 ratings over 3,000 users × 80 restaurants)
- Global-mean RMSE on held-out 20%: **1.1748**
- Item-based RMSE on held-out 20%: **1.0055**

The item-based predictor reduces test RMSE by about 0.17 versus the global-mean
baseline. Even though the matrix is about 92% sparse, user mean-centred item-item
cosine similarity finds enough positively correlated item neighbours from the
user's rated items to outperform the global baseline. The neighbour rule is: take
items the user rated in the training data with strictly positive similarity to
the target, keep at most 10 with highest similarity (ties broken by smaller
restaurant_id), and predict `user_mean + sum(sim * centred_rating) / sum(|sim|)`;
fall back to the user mean, or the global training mean if the user has no
ratings.

### Top-5 recommendations (refit on all ratings, excluding already-rated items)

| User | Top-5 recommended restaurant IDs (predicted rating) |
|---:|---|
| 1 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |

User 3 has only three ratings (all 4.0); for most unrated restaurants there is no
positively similar rated neighbour, so the prediction falls back to the user mean
of 4.0 and the tie-break rule (smaller restaurant_id first) selects 1, 11, 12,
13, 14.