import pandas as pd
import numpy as np


def _parse_datetime_safe(series: pd.Series) -> pd.Series:
    """Parse datetime strings safely (handles both ISO and mixed formats)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce")


def build_features(df, freq_counts):
    """
    Takes raw dataframe and extracts features.
    freq_counts is a dictionary {restaurant_id: count} from the TRAINING set.
    """
    df = df.copy()

    # 0. Ensure order_ts is datetime (handles API JSON strings and CSV strings)
    if "order_ts" in df.columns:
        df["order_ts"] = _parse_datetime_safe(df["order_ts"])

    # 1. Join restaurant data (cuisine, rating, avg_prep_min, price_tier)
    rest = pd.read_csv("data/restaurants.csv")
    df = df.merge(rest, on="restaurant_id", how="left")

    # 2. Extract hour and peak flag
    df["hour"] = df["order_ts"].dt.hour
    df["is_peak"] = df["hour"].between(19, 21).astype(int)

    # 3. Cyclical encoding for hour (so 23:00 and 00:00 are close together mathematically)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # 4. Frequency encode restaurant_id using ONLY training counts
    df["rest_freq"] = df["restaurant_id"].map(freq_counts).fillna(0)

    # 5. Interaction feature: Distance x Rain indicator
    is_rain = (df["weather"] == "rain").astype(int)
    is_heavy_rain = (df["weather"] == "heavy_rain").astype(int)
    df["dist_x_rain"] = df["distance_km"] * (is_rain | is_heavy_rain)

    # 6. Binned feature: Distance bands
    df["dist_bin"] = pd.cut(
        df["distance_km"], bins=[0, 3, 8, 25], labels=["short", "medium", "long"]
    ).astype(str)

    return df