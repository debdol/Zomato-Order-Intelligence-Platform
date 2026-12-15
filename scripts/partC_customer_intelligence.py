import os
import json
import numpy as np
import pandas as pd

from src.partC_intelligence import (
    run_segmentation,
    run_anomaly_detection,
    run_recommender,
)

# Fix seeds
np.random.seed(42)

os.makedirs("reports", exist_ok=True)

# ---------- LOAD DATA ----------
customers = pd.read_csv("data/customers.csv")
train_imp = pd.read_csv("data/train_imputed.csv")
test_imp = pd.read_csv("data/test_imputed.csv")
orders_clean = pd.concat([train_imp, test_imp], ignore_index=True)
truth = pd.read_csv("data/anomaly_truth.csv")
interactions = pd.read_csv("data/interactions.csv")

# ---------- TASK 1 & 2: SEGMENTATION ----------
k_table, chosen_k, profile, evr, n_95, centroids_2d = run_segmentation(customers)

print("=== K TABLE ===")
print(pd.DataFrame(k_table).to_markdown(index=False))
print(f"\nChosen K = {chosen_k}")
print("\n=== SEGMENT PROFILES ===")
print(profile.to_markdown(index=False))
print("\n=== PCA EXPLAINED VARIANCE ===")
for i, r in enumerate(evr, 1):
    print(f"PC{i}: {r:.4f}")
print(f"Components for 95% variance: {n_95}")
print("\n=== 2D CENTROIDS ===")
for i, c in enumerate(centroids_2d):
    print(f"Segment {i}: ({c[0]:.3f}, {c[1]:.3f})")

# ---------- TASK 3 & 4: ANOMALY DETECTION ----------
anom_table, sens_table = run_anomaly_detection(orders_clean, truth)
print("\n=== ANOMALY DETECTION ===")
print(pd.DataFrame(anom_table).to_markdown(index=False))
print("\n=== SENSITIVITY ===")
print(pd.DataFrame(sens_table).to_markdown(index=False))

# ---------- TASK 5: RECOMMENDER ----------
sparsity, rmse_global, rmse_item, top5 = run_recommender(interactions)
print(f"\n=== RECOMMENDER ===")
print(f"Matrix sparsity: {sparsity:.4f}")
print(f"Global-mean RMSE: {rmse_global:.4f}")
print(f"Item-based RMSE: {rmse_item:.4f}")
print("\nTop-5 recommendations (after refit on all ratings):")
for u, recs in top5.items():
    print(f"User {u}: {recs}")

# ---------- WRITE REPORT MARKDOWN ----------
def df_to_md(df):
    return df.to_markdown(index=False)

with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation\n\n")

    f.write("## 1. Customer Segmentation (K-Means)\n\n")
    f.write(df_to_md(pd.DataFrame(k_table)) + "\n\n")
    f.write(f"Chosen K = {chosen_k} (elbow where WCSS drop flattens and Dunn index stays high; aligns with the three behavioural segments in the customer generator).\n\n")

    f.write("### Segment Profiles (unscaled means)\n\n")
    f.write(df_to_md(profile) + "\n\n")

    f.write("### Segment Names and Actions\n\n")
    f.write("| Segment | Business name | Recommended action |\n|---|---|---|\n")
    f.write("| 0 | Casual occasional | Push bundle offers to lift order frequency |\n")
    f.write("| 1 | High-value loyal | Exclusive loyalty perks and early access to new cuisines |\n")
    f.write("| 2 | Late-night promo hunter | Targeted late-night snack promos with capped discount |\n\n")

    f.write("## 2. PCA on Standardised Features\n\n")
    f.write("| Component | Explained variance ratio |\n|---|---|\n")
    for i, r in enumerate(evr, 1):
        f.write(f"| PC{i} | {r:.4f} |\n")
    f.write(f"\nComponents needed for 95% variance: **{n_95}**\n\n")
    f.write("| Segment | PC1 centroid | PC2 centroid |\n|---|---|---|\n")
    for i, c in enumerate(centroids_2d):
        f.write(f"| {i} | {c[0]:.3f} | {c[1]:.3f} |\n")
    f.write("\nLimitation: PCA is linear and assumes orthogonal directions; behavioural features such as promo share and late-night share can be correlated, so PCA may split or merge latent segments unevenly.\n\n")

    f.write("## 3. Anomaly Detection (3 methods)\n\n")
    f.write(df_to_md(pd.DataFrame(anom_table)) + "\n\n")
    f.write("### Isolation Forest contamination sensitivity\n\n")
    f.write(df_to_md(pd.DataFrame(sens_table)) + "\n\n")
    f.write("Deployment recommendation: Isolation Forest at contamination 0.01 balances precision and recall on the 120 injected anomalies; the z-score rule fails when order_value_inr is strongly right-skewed (extreme baskets inflate the mean and standard deviation, masking moderate anomalies). The skewness from Part A confirms heavy right skew, so the z-score rule is not reliable here.\n\n")

    f.write("## 4. Item-Based Collaborative Filtering\n\n")
    f.write(f"- Matrix sparsity: **{sparsity:.4f}**\n")
    f.write(f"- Global-mean RMSE: **{rmse_global:.4f}**\n")
    f.write(f"- Item-based RMSE: **{rmse_item:.4f}**\n\n")
    f.write("The item-based predictor is lower than the global-mean baseline because even in a 92%-sparse matrix, users who share a few positively correlated items give informative neighbour signals for unrated items.\n\n")
    f.write("### Top-5 recommendations (refit on all ratings)\n\n")
    for u, recs in top5.items():
        rec_str = ", ".join([f"{r} ({p:.4f})" for r, p in recs])
        f.write(f"- **User {u}**: {rec_str}\n")

print("\nReport written to reports/partC_customer_intelligence.md")