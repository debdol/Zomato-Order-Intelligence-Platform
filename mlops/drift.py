import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min", "rider_load"}  # still monitored as data inputs


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> tuple[float, int]:
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0, 0
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, qs))
    if len(edges) < 2:
        return 0.0, 1
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = exp_counts / max(1, len(expected))
    act_pct = act_counts / max(1, len(actual))
    exp_pct = np.where(exp_pct == 0, 1e-4, exp_pct)
    act_pct = np.where(act_pct == 0, 1e-4, act_pct)
    total = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    used_bins = len(edges) - 1
    return float(total), used_bins


def classify_psi(v: float) -> str:
    if v < 0.1:
        return "no drift"
    if v <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame):
    rows = []
    for feat in NUMERIC_FEATURES:
        if feat not in ref_df.columns or feat not in cur_df.columns:
            continue
        ref = ref_df[feat].astype(float).values
        cur = cur_df[feat].astype(float).values
        ref_valid = ref[~np.isnan(ref)]
        cur_valid = cur[~np.isnan(cur)]
        ks_stat, ks_p = ks_2samp(ref_valid, cur_valid) if len(ref_valid) and len(cur_valid) else (0.0, 1.0)
        psi_val, bins_used = psi(ref, cur)
        rows.append({
            "feature": feat,
            "is_model_feature": "no" if feat in NOT_MODEL_FEATURES else "yes",
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 6),
            "psi": round(psi_val, 4),
            "bins_used": int(bins_used),
            "status": classify_psi(psi_val),
        })
    return pd.DataFrame(rows)


def compute_weather_psi(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> float:
    cats = ["clear", "rain", "heavy_rain", "missing"]
    ref = ref_df["weather"].fillna("missing").astype(str).str.strip().values
    cur = cur_df["weather"].fillna("missing").astype(str).str.strip().values
    ref_counts = np.array([np.sum(ref == c) for c in cats], dtype=float)
    cur_counts = np.array([np.sum(cur == c) for c in cats], dtype=float)
    ref_pct = ref_counts / max(1, ref_counts.sum())
    cur_pct = cur_counts / max(1, cur_counts.sum())
    ref_pct = np.where(ref_pct == 0, 1e-4, ref_pct)
    cur_pct = np.where(cur_pct == 0, 1e-4, cur_pct)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def make_shifted_test(test_df: pd.DataFrame, target_heavy_share: float = 0.25,
                      distance_increase: float = 4.0, seed: int = 42) -> pd.DataFrame:
    df = test_df.copy()
    rng = np.random.RandomState(seed)
    df["distance_km"] = df["distance_km"].astype(float) + distance_increase

    n = len(df)
    target_heavy = int(round(target_heavy_share * n))
    weather = df["weather"].fillna("missing").astype(str).str.strip().values
    current_heavy = int(np.sum(weather == "heavy_rain"))
    need = max(0, target_heavy - current_heavy)
    eligible = np.where(weather != "heavy_rain")[0]
    if need > 0 and len(eligible) > 0:
        chosen = rng.choice(eligible, size=min(need, len(eligible)), replace=False)
        weather[chosen] = "heavy_rain"
    df["weather"] = weather
    return df