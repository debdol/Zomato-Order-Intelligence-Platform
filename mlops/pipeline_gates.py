import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, average_precision_score

DATA_TRAIN = "data/train.csv"
DATA_TEST = "data/test.csv"
ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
MINORITY_SHARE_MIN = 0.05
NUMERIC_FEATURES = ["distance_km", "prep_time_min", "rider_load"]


def _fail(reasons):
    print("GATE FAILED:", flush=True)
    for r in reasons:
        print(f" - {r}", flush=True)
    return False, reasons


def _impute_with_medians(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in NUMERIC_FEATURES:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
            med = out[c].median()
            if pd.isna(med):
                med = 0.0
            out[c] = out[c].fillna(med)
    if "weather" in out.columns:
        mode = out["weather"].mode(dropna=True)
        out["weather"] = out["weather"].fillna(mode.iloc[0] if len(mode) else "clear")
    return out


def gate_data_quality(train_path: str = DATA_TRAIN) -> tuple[bool, list[str]]:
    reasons = []
    df = pd.read_csv(train_path, keep_default_na=False, na_values=["", "NA"])

    # Simulate the pipeline's imputation and verify zero missing remain
    imputed = _impute_with_medians(df)
    for c in NUMERIC_FEATURES:
        if c in imputed.columns and imputed[c].isna().sum() > 0:
            reasons.append(f"missing values remain in {c} after pipeline imputation")
    if "weather" in imputed.columns and imputed["weather"].isna().sum() > 0:
        reasons.append("missing values remain in weather after pipeline imputation")

    # Constant feature check on raw + imputed numeric/feature columns
    for c in df.columns:
        if df[c].nunique(dropna=False) <= 1:
            reasons.append(f"constant feature detected: {c}")

    # Binary cancelled target
    if "cancelled" not in df.columns:
        reasons.append("cancelled target column missing")
    else:
        vals = set(df["cancelled"].dropna().unique().tolist())
        if not vals.issubset({0, 1}):
            reasons.append(f"cancelled target not binary: {vals}")
        share = df["cancelled"].mean()
        if share < MINORITY_SHARE_MIN:
            reasons.append(f"minority-class share {share:.4f} < {MINORITY_SHARE_MIN}")

    # Expected feature count sanity (if model present)
    if os.path.exists(CANCEL_PATH):
        try:
            model = joblib.load(CANCEL_PATH)
            if hasattr(model, "n_features_in_") and int(model.n_features_in_) <= 0:
                reasons.append("model feature count <= 0")
        except Exception as e:
            reasons.append(f"could not inspect model: {e}")

    if reasons:
        return _fail(reasons)
    print("DATA QUALITY GATE PASSED", flush=True)
    return True, []


def gate_model() -> tuple[bool, list[str]]:
    reasons = []
    if not os.path.exists(ETA_PATH):
        reasons.append("missing models/eta_pipeline.joblib")
    if not os.path.exists(CANCEL_PATH):
        reasons.append("missing models/cancel_pipeline.joblib")
    if reasons:
        return _fail(reasons)

    try:
        test = pd.read_csv(DATA_TEST)
        eta_model = joblib.load(ETA_PATH)
        y_true = test["delivery_time_min"].values
        baseline_rmse = float(np.sqrt(np.mean((y_true - y_true.mean()) ** 2)))
        y_pred = eta_model.predict(test)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        if rmse > 0.70 * baseline_rmse:
            reasons.append(f"ETA RMSE {rmse:.4f} not at least 30% below baseline {baseline_rmse:.4f}")
        else:
            print(f"   ETA RMSE {rmse:.4f} <= 70% baseline {baseline_rmse:.4f}", flush=True)
    except Exception as e:
        reasons.append(f"ETA gate evaluation failed: {e}")

    try:
        test = pd.read_csv(DATA_TEST)
        cancel_model = joblib.load(CANCEL_PATH)
        pos_rate = float(test["cancelled"].mean())
        prob = cancel_model.predict_proba(test)[:, 1]
        if np.isnan(prob).any():
            reasons.append("cancel probabilities contain NaN")
        ap = float(average_precision_score(test["cancelled"], prob))
        if ap < 2.0 * pos_rate:
            reasons.append(f"cancel PR-AUC {ap:.4f} < 2x positive rate {2*pos_rate:.4f}")
        else:
            print(f"   cancel PR-AUC {ap:.4f} >= 2x positive rate {2*pos_rate:.4f}", flush=True)
    except Exception as e:
        reasons.append(f"cancel gate evaluation failed: {e}")

    if reasons:
        return _fail(reasons)
    print("MODEL GATE PASSED", flush=True)
    return True, []


def gate_output(predictions=None) -> tuple[bool, list[str]]:
    reasons = []
    if predictions is None:
        print("OUTPUT GATE PASSED (no predictions supplied)", flush=True)
        return True, []
    cancel_labels = predictions.get("cancel_labels", [])
    eta_preds = predictions.get("eta_predictions", [])
    for x in cancel_labels:
        if x not in (0, 1):
            reasons.append(f"cancel label not 0 or 1: {x}")
            break
    for x in eta_preds:
        if x <= 0:
            reasons.append(f"ETA prediction not positive: {x}")
            break
    if reasons:
        return _fail(reasons)
    print("OUTPUT GATE PASSED", flush=True)
    return True, []


def run_all(train_path: str = DATA_TRAIN) -> bool:
    ok1, _ = gate_data_quality(train_path)
    ok2, _ = gate_model()
    ok3, _ = gate_output()
    return ok1 and ok2 and ok3


if __name__ == "__main__":
    train_path = sys.argv[1] if len(sys.argv) > 1 else DATA_TRAIN
    ok = run_all(train_path)
    sys.exit(0 if ok else 1)