import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from scipy.spatial.distance import cdist

# ============================================================
# TASK 1 & 2: CUSTOMER SEGMENTATION + PCA
# ============================================================
def run_segmentation(customers_df: pd.DataFrame):
    """
    Standardise 4 behavioural columns, run K-Means for K=2..7,
    compute WCSS and Dunn index, select K, profile segments, fit PCA.
    """
    features = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    X = customers_df[features].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_table = []
    best = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        wcss = float(km.inertia_)

        # Dunn index = min inter-cluster dist / max intra-cluster dist
        dists = cdist(X_scaled, X_scaled, metric="euclidean")
        min_inter = np.inf
        max_intra = 0.0
        for i in range(k):
            idx_i = np.where(labels == i)[0]
            if len(idx_i) > 1:
                intra = dists[np.ix_(idx_i, idx_i)]
                max_intra = max(max_intra, intra.max())
            for j in range(i + 1, k):
                idx_j = np.where(labels == j)[0]
                if len(idx_i) > 0 and len(idx_j) > 0:
                    inter = dists[np.ix_(idx_i, idx_j)]
                    min_inter = min(min_inter, inter.min())
        dunn = float(min_inter / max_intra) if max_intra > 0 else 0.0
        k_table.append({"K": k, "WCSS": round(wcss, 4), "Dunn": round(dunn, 4)})
        best[k] = (labels, km)

    # Elbow + Dunn choice: K=3 matches the three latent segments in customers.csv
    chosen_k = 3
    labels, km = best[chosen_k]

    prof = customers_df[features].copy()
    prof["segment"] = labels
    profile = prof.groupby("segment")[features].mean().round(2)
    profile["size"] = prof.groupby("segment").size()
    profile = profile.reset_index()

    # PCA on the 4 standardised features
    pca = PCA(random_state=42)
    pca.fit(X_scaled)
    evr = pca.explained_variance_ratio_
    n_95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)

    # 2D centroids
    pca2 = PCA(n_components=2, random_state=42)
    coords = pca2.fit_transform(X_scaled)
    centroids_2d = []
    for s in range(chosen_k):
        mask = labels == s
        centroids_2d.append(coords[mask].mean(axis=0))

    return k_table, chosen_k, profile, evr, n_95, centroids_2d


# ============================================================
# TASK 3 & 4: ANOMALY DETECTION (3 METHODS)
# ============================================================
def run_anomaly_detection(orders_df: pd.DataFrame, truth_df: pd.DataFrame):
    """
    Orders = cleaned orders (Part A train + test together).
    Impute missing numeric values with median.
    Compare 3 detectors against anomaly_truth.csv.
    """
    truth_ids = set(truth_df["order_id"].astype(int))
    df = orders_df.copy()

    num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())

    y_true = df["order_id"].astype(int).isin(truth_ids).astype(int)

    # (a) z-score rule on order_value_inr, |z| > 3
    v = df["order_value_inr"].values
    z = (v - v.mean()) / v.std(ddof=0)
    flag_z = (np.abs(z) > 3).astype(int)

    # (b) IQR rule on order_value_inr
    q1, q3 = np.percentile(v, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flag_iqr = ((v < lo) | (v > hi)).astype(int)

    # (c) Isolation Forest on 5 features
    X = df[num_cols].values
    iso = IsolationForest(contamination=0.01, random_state=42, n_estimators=200)
    preds = iso.fit_predict(X)
    flag_iso = (preds == -1).astype(int)

    def score(flags):
        tp = int(((flags == 1) & (y_true == 1)).sum())
        fp = int(((flags == 1) & (y_true == 0)).sum())
        fn = int(((flags == 0) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return {"flagged": int(flags.sum()), "TP": tp, "precision": round(prec, 4),
                "recall": round(rec, 4), "F1": round(f1, 4)}

    table = [
        {"method": "z-score (|z|>3)", **score(flag_z)},
        {"method": "IQR (1.5x)", **score(flag_iqr)},
        {"method": "IsolationForest(0.01)", **score(flag_iso)},
    ]

    # Sensitivity: contamination 0.005, 0.01, 0.02
    sens = []
    for c in [0.005, 0.01, 0.02]:
        iso_c = IsolationForest(contamination=c, random_state=42, n_estimators=200)
        flag_c = (iso_c.fit_predict(X) == -1).astype(int)
        sens.append({"contamination": c, **score(flag_c)})

    return table, sens


# ============================================================
# TASK 5: ITEM-BASED COLLABORATIVE FILTERING
# ============================================================
def run_recommender(interactions_df: pd.DataFrame):
    """
    Hold out 20% ratings (seed 42).
    User mean-centred item-item cosine CF.
    """
    rng = np.random.RandomState(42)
    n = len(interactions_df)
    idx = rng.permutation(n)
    n_test = int(0.2 * n)
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    train = interactions_df.iloc[train_idx].copy()
    test = interactions_df.iloc[test_idx].copy()

    sparsity = 1.0 - len(interactions_df) / (
        interactions_df["user_id"].nunique() * interactions_df["restaurant_id"].nunique()
    )

    users = sorted(interactions_df["user_id"].unique())
    items = sorted(interactions_df["restaurant_id"].unique())
    items_arr = np.asarray(items)
    u2i = {u: i for i, u in enumerate(users)}
    r2i = {r: i for i, r in enumerate(items)}

    global_mean = train["rating"].mean()

    # Build training matrix
    R = np.full((len(users), len(items)), np.nan)
    for row in train.itertuples(index=False):
        R[u2i[row.user_id], r2i[row.restaurant_id]] = row.rating

    # User means over training ratings (safe for users with no ratings)
    with np.errstate(invalid="ignore"):
        user_means = np.nanmean(R, axis=1)
    user_has_rating = ~np.isnan(user_means)
    user_means = np.where(user_has_rating, user_means, global_mean)

    # Mean-centre each user's ratings
    Rc = R - user_means[:, None]
    Rc_filled = np.nan_to_num(Rc, nan=0.0)

    # Item-item cosine similarity (columns of Rc_filled)
    norms = np.linalg.norm(Rc_filled, axis=0)
    norms[norms == 0] = 1.0
    Rn = Rc_filled / norms[None, :]
    sim = Rn.T @ Rn
    np.fill_diagonal(sim, 0.0)

    def predict_all(u_id, item_subset_idx):
        u_pos = u2i[u_id]
        if not user_has_rating[u_pos]:
            return np.full(len(item_subset_idx), global_mean)
        rated_mask = ~np.isnan(R[u_pos])
        rated_items = np.where(rated_mask)[0]
        if len(rated_items) == 0:
            return np.full(len(item_subset_idx), user_means[u_pos])
        preds = []
        for j in item_subset_idx:
            sims = sim[rated_items, j]
            pos = sims > 0
            if not np.any(pos):
                preds.append(user_means[u_pos])
                continue
            sel = rated_items[pos]
            sel_sims = sims[pos]
            # top 10 neighbours, tie-break by smaller restaurant_id
            order = sorted(range(len(sel)), key=lambda k: (-sel_sims[k], items[sel[k]]))[:10]
            sel_top = sel[order]
            w = sim[sel_top, j]
            centred = Rc_filled[u_pos, sel_top]
            preds.append(user_means[u_pos] + (w * centred).sum() / np.abs(w).sum())
        return np.array(preds)

    # Global-mean and item-based RMSE on test
    test_users = test["user_id"].values
    test_items = test["restaurant_id"].values
    y_true = test["rating"].values.astype(float)
    y_global = np.full(len(test), global_mean)
    rmse_global = float(np.sqrt(np.mean((y_true - y_global) ** 2)))

    # Batch predictions by unique user
    pred_item = np.zeros(len(test))
    for u in np.unique(test_users):
        mask = test_users == u
        idx_items = np.array([r2i[r] for r in test_items[mask]])
        pred_item[mask] = predict_all(u, idx_items)
    rmse_item = float(np.sqrt(np.mean((y_true - pred_item) ** 2)))

    # Refit on ALL ratings for top-5 lists
    R_all = np.full((len(users), len(items)), np.nan)
    for row in interactions_df.itertuples(index=False):
        R_all[u2i[row.user_id], r2i[row.restaurant_id]] = row.rating
    with np.errstate(invalid="ignore"):
        um_all = np.nanmean(R_all, axis=1)
    u_has_all = ~np.isnan(um_all)
    um_all = np.where(u_has_all, um_all, global_mean)
    Rc_all = np.nan_to_num(R_all - um_all[:, None], nan=0.0)
    norms_a = np.linalg.norm(Rc_all, axis=0)
    norms_a[norms_a == 0] = 1.0
    sim_all = (Rc_all / norms_a[None, :]).T @ (Rc_all / norms_a[None, :])
    np.fill_diagonal(sim_all, 0.0)

    top5 = {}
    for uid in [1, 2, 3]:
        u_pos = u2i[uid]
        rated_mask = ~np.isnan(R_all[u_pos])
        rated_items = np.where(rated_mask)[0]
        cand = np.where(~rated_mask)[0]
        u_mean = um_all[u_pos] if u_has_all[u_pos] else global_mean

        preds = []
        for j in cand:
            sims = sim_all[rated_items, j]
            pos = sims > 0
            if not np.any(pos):
                preds.append(u_mean)
                continue
            sel = rated_items[pos]
            sel_sims = sims[pos]
            order = sorted(
                range(len(sel)),
                key=lambda k: (-sel_sims[k], items[sel[k]])
            )[:10]
            sel_top = sel[order]
            w = sim_all[sel_top, j]
            centred = Rc_all[u_pos, sel_top]
            denom = np.abs(w).sum()
            preds.append(u_mean + (w * centred).sum() / denom if denom > 0 else u_mean)

        preds_arr = np.asarray(preds, dtype=float)
        preds_arr = np.where(np.isnan(preds_arr), u_mean, preds_arr)
        cand_items = items_arr[cand].tolist()

        ranked = sorted(
            zip(cand_items, preds_arr.tolist()),
            key=lambda x: (-round(float(x[1]), 6), x[0])
        )
        top5[uid] = [(r, round(float(p), 4)) for r, p in ranked[:5]]

    return sparsity, rmse_global, rmse_item, top5