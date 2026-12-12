import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def clean_orders(df):
    log = []
    def snapshot(step_name, df):
        missing = df[["distance_km","prep_time_min","rider_load","weather"]].isna().sum().sum()
        log.append((step_name, len(df), int(missing)))
    
    snapshot("raw", df)
    
    # STEP 1: Remove exact duplicates
    df = df.drop_duplicates(keep="first")
    snapshot("after step 1: drop duplicates", df)
    
    # STEP 2: Standardise strings
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    df["weather"] = df["weather"].str.strip().str.lower()
    snapshot("after step 2: standardise strings", df)
    
    # STEP 3: Fix types
    def parse_value(v):
        if isinstance(v, str):
            v = v.replace("INR", "").replace(",", "").strip()
        return float(v)
    df["order_value_inr"] = df["order_value_inr"].apply(parse_value)
    
    def parse_ts(v):
        v = str(v).strip()
        if "/" in v:
            return pd.to_datetime(v, format="%d/%m/%Y %H:%M")
        return pd.to_datetime(v, format="%Y-%m-%d %H:%M")
    df["order_ts"] = df["order_ts"].apply(parse_ts)
    snapshot("after step 3: fix types", df)
    
    # STEP 4: Remove impossible values
    df = df[df["items"] >= 1]
    df = df[df["distance_km"].isna() | (df["distance_km"] > 0)]
    snapshot("after step 4: remove impossible", df)
    
    df = df.reset_index(drop=True)
    
    # Assertions (Safety Checks)
    assert df.duplicated().sum() == 0
    assert set(df["city"].unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    assert (df["items"] >= 1).all()
    assert (df["distance_km"].dropna() > 0).all()
    assert df["order_ts"].notna().all()
    assert df["order_ts"].between("2026-01-01", "2026-04-30 23:59").all()
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])
    
    return df, log

def split_data(df):
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["cancelled"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)

def flag_outliers(train, test):
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    for df, name in [(train, "train"), (test, "test")]:
        df["is_value_outlier"] = ((df["order_value_inr"] < lo) | (df["order_value_inr"] > hi)).astype(int)
        print(f"{name} outliers flagged: {df['is_value_outlier'].sum()}")
    return train, test

def impute_train_test(train, test):
    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    medians = train[num_cols].median()
    weather_mode = train["weather"].mode()[0]
    for df in [train, test]:
        for c in num_cols:
            df[c] = df[c].fillna(medians[c])
        df["weather"] = df["weather"].fillna(weather_mode)
    assert train[num_cols + ["weather"]].isna().sum().sum() == 0
    assert test[num_cols + ["weather"]].isna().sum().sum() == 0
    return train, test