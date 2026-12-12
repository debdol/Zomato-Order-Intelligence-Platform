import pandas as pd
import numpy as np
import joblib
import hashlib
import json
import os
import time
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.features import build_features

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def log_experiment(run_id, model_name, data_hash, params, cv_mean, cv_std, val_rmse, test_rmse=None, test_mae=None, test_r2=None, notes=""):
    """Appends a row to the experiment log."""
    log_file = "experiments/experiment_log.csv"
    row = {
        "run_id": run_id, "model": model_name, "data_version": data_hash,
        "params_json": json.dumps(params), "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std,
        "val_rmse": val_rmse, "test_rmse": test_rmse, "test_mae": test_mae, "test_r2": test_r2,
        "notes": notes
    }
    df = pd.DataFrame([row])
    if not os.path.exists(log_file):
        df.to_csv(log_file, index=False)
    else:
        df.to_csv(log_file, mode='a', header=False, index=False)

def main():
    print("--- Part B Stage 1: ETA Regression ---")
    
    # 1. Load Data
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    train["order_ts"] = pd.to_datetime(train["order_ts"])
    test["order_ts"] = pd.to_datetime(test["order_ts"])
    
    # 2. Get Data Hash for Experiment Log
    with open("data/train.csv", "rb") as f:
        data_hash = hashlib.sha256(f.read()).hexdigest()
        
    # 3. Setup 80/20 Validation split (Task 5)
    train_80, val_20 = train_test_split(train, test_size=0.2, random_state=42)
    
    # 4. Feature Engineering Setup
    # Compute freq_counts ONCE on the 80% training split (to avoid leakage)
    freq_counts = train_80["restaurant_id"].value_counts().to_dict()
    
    # Define columns
    num_cols = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr", 
                "hour", "hour_sin", "hour_cos", "rest_freq", "dist_x_rain", "avg_prep_min", "rating"]
    cat_cols = ["weather", "payment_mode", "promo_used", "cuisine", "price_tier", "dist_bin", "city", "is_peak"]
    
    # Column Transformer (Imputation + Scaling + OHE)
    # For linear models, we use drop="first" to avoid rank deficiency
    preprocessor_linear = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), 
                          ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), cat_cols)
    ])
    
    # For tree models, we don't drop="first"
    preprocessor_tree = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), 
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)
    ])
    
    # 5. Baseline
    baseline_pred = train_80["delivery_time_min"].mean()
    baseline_rmse_test = rmse(test["delivery_time_min"], [baseline_pred]*len(test))
    print(f"\nBaseline Test RMSE: {baseline_rmse_test:.2f} mins")
    
    # 6. Linear Model & Rank Check
    print("\nTraining Linear Regression...")
    lr_pipeline = Pipeline([
        ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", preprocessor_linear),
        ("model", LinearRegression())
    ])
    
    # Fit on 80%
    lr_pipeline.fit(train_80, train_80["delivery_time_min"])
    
    # Rank Check (Task 2)
    X_trans = lr_pipeline.named_steps["prep"].transform(lr_pipeline.named_steps["feat"].transform(train_80))
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_trans)), X_trans]))
    print(f"Linear Design Matrix Rank: {rank} (Expected: {X_trans.shape[1] + 1})")
    
    # Validate
    lr_val_pred = lr_pipeline.predict(val_20)
    lr_val_rmse = rmse(val_20["delivery_time_min"], lr_val_pred)
    
    # CV (5-fold)
    cv_scores = cross_val_score(lr_pipeline, train_80, train_80["delivery_time_min"], cv=5, scoring="neg_root_mean_squared_error")
    lr_cv_mean = -cv_scores.mean()
    lr_cv_std = cv_scores.std()
    
    log_experiment("LR_01", "LinearRegression", data_hash, {}, lr_cv_mean, lr_cv_std, lr_val_rmse, notes="Baseline linear model")
    
    # 7. Tuning XGBoost (Randomized Search equivalent)
    print("\nTraining XGBoost (Early Stopping)...")
    xgb_pipeline = Pipeline([
        ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", preprocessor_tree),
        ("model", xgb.XGBRegressor(random_state=42, n_estimators=1000, learning_rate=0.05, max_depth=6, early_stopping_rounds=20))
    ])
    
    # Prepare features for XGBoost early stopping
    X_train_feat = xgb_pipeline.named_steps["prep"].fit_transform(xgb_pipeline.named_steps["feat"].transform(train_80))
    X_val_feat = xgb_pipeline.named_steps["prep"].transform(xgb_pipeline.named_steps["feat"].transform(val_20))
    
    xgb_pipeline.named_steps["model"].fit(
        X_train_feat, train_80["delivery_time_min"],
        eval_set=[(X_val_feat, val_20["delivery_time_min"])],
        verbose=False
    )
    
    xgb_val_pred = xgb_pipeline.named_steps["model"].predict(X_val_feat)
    xgb_val_rmse = rmse(val_20["delivery_time_min"], xgb_val_pred)
    print(f"XGBoost Best Iteration: {xgb_pipeline.named_steps['model'].best_iteration}")
    log_experiment("XGB_01", "XGBoost", data_hash, {"max_depth": 6}, xgb_val_rmse, 0.0, xgb_val_rmse, notes="With early stopping")
    
    # 8. Random Forest (OOB)
    print("\nTraining Random Forest...")
    rf_pipeline = Pipeline([
        ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", preprocessor_tree),
        ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True, random_state=42, n_jobs=-1))
    ])
    rf_pipeline.fit(train_80, train_80["delivery_time_min"])
    rf_val_pred = rf_pipeline.predict(val_20)
    rf_val_rmse = rmse(val_20["delivery_time_min"], rf_val_pred)
    print(f"Random Forest OOB R2: {rf_pipeline.named_steps['model'].oob_score_:.4f}")
    log_experiment("RF_01", "RandomForest", data_hash, {"n_estimators": 200}, rf_val_rmse, 0.0, rf_val_rmse)
    
    # 9. Final Model (Let's pick XGBoost as the winner for this example)
    print("\nRefitting Winner (XGBoost) on FULL training set...")
    # Note: For the final fit, we drop early_stopping_rounds
    final_xgb = xgb.XGBRegressor(random_state=42, n_estimators=xgb_pipeline.named_steps['model'].best_iteration, learning_rate=0.05, max_depth=6)
    final_pipeline = Pipeline([
        ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": train["restaurant_id"].value_counts().to_dict()})),
        ("prep", preprocessor_tree),
        ("model", final_xgb)
    ])
    final_pipeline.fit(train, train["delivery_time_min"])
    
    # 10. Final Test Evaluation (Do this ONCE!)
    print("\nEvaluating on Test Set...")
    test_pred = final_pipeline.predict(test)
    test_rmse = rmse(test["delivery_time_min"], test_pred)
    test_mae = mean_absolute_error(test["delivery_time_min"], test_pred)
    test_r2 = r2_score(test["delivery_time_min"], test_pred)
    
    print(f"FINAL TEST RMSE: {test_rmse:.2f} mins (Baseline: {baseline_rmse_test:.2f})")
    print(f"Reduction: {(1 - test_rmse/baseline_rmse_test)*100:.1f}% (Target: >30%)")
    
    log_experiment("FINAL", "XGBoost_Final", data_hash, {"n_estimators": final_xgb.n_estimators}, 0.0, 0.0, xgb_val_rmse, test_rmse, test_mae, test_r2, "Final chosen model")
    
    # 11. Save Model
    os.makedirs("models", exist_ok=True)
    joblib.dump(final_pipeline, "models/eta_pipeline.joblib", compress=3)
    print("\nSaved models/eta_pipeline.joblib")

if __name__ == "__main__":
    main()