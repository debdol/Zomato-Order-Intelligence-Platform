import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve, auc, average_precision_score)
import xgboost as xgb
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import shap

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.features import build_features

def pr_auc(y_true, y_probs):
    return average_precision_score(y_true, y_probs)

def main():
    print("--- Part B Stage 2: Cancellation Risk ---")
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    train["order_ts"] = pd.to_datetime(train["order_ts"])
    test["order_ts"] = pd.to_datetime(test["order_ts"])
    
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    
    # 1. Framing
    y_train = train["cancelled"]
    y_test = test["cancelled"]
    print(f"Train Positives: {y_train.sum()} / {len(y_train)} ({y_train.mean()*100:.2f}%)")
    print(f"Test Positives: {y_test.sum()} / {len(y_test)} ({y_test.mean()*100:.2f}%)")
    print(f"Dummy Accuracy (Never Cancel): {1 - y_test.mean():.4f}")
    print(f"No-Skill PR-AUC (Positive Rate): {y_test.mean():.4f}")

    # 2. Leakage Audit
    print("\n--- Leakage Audit ---")
    leaky_cols = ["refund_issued", "delivery_time_min"]
    num_cols = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr", "hour", "hour_sin", "hour_cos", "rest_freq", "dist_x_rain", "avg_prep_min", "rating"]
    cat_cols = ["weather", "payment_mode", "promo_used", "cuisine", "price_tier", "dist_bin", "city", "is_peak"]
    
    # Preprocessor for Logistic Regression (Linear) - drop="first"
    pre_lin = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))]), cat_cols)
    ])
    # Preprocessor for Trees (Full OHE)
    pre_tree = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
    ])
    
    # Fit a leaky model just to prove it fails at serving time
    leaky_pipeline = Pipeline([
        ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", pre_lin),
        ("model", LogisticRegression())
    ])
    # Train on leaky features
    train_leaky = train.copy()
    train_leaky["refund_issued"] = train["refund_issued"]
    train_leaky["delivery_time_min"] = train["delivery_time_min"]
    
    leaky_num_cols = num_cols + leaky_cols
    leaky_pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), leaky_num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))]), cat_cols)
    ])
    leaky_pipe = Pipeline([
        ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", leaky_pre),
        ("model", LogisticRegression(max_iter=1000))
    ])
    leaky_pipe.fit(train_leaky, y_train)
    leaky_preds = leaky_pipe.predict_proba(test)[:, 1]
    print(f"Leaky Model Test ROC-AUC: {roc_auc_score(y_test, leaky_preds):.4f} (Unrealistically high)")

    # 3. Logistic Regression (Default vs Weighted)
    print("\n--- Logistic Regression ---")
    lr_pipeline = Pipeline([
        ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", pre_lin),
        ("model", LogisticRegression(max_iter=1000))
    ])
    lr_pipeline.fit(train, y_train)
    lr_probs = lr_pipeline.predict_proba(test)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(int)
    
    cm = confusion_matrix(y_test, lr_preds)
    print("Confusion Matrix (Default 0.5):\n", cm)
    print(f"Precision: {precision_score(y_test, lr_preds):.4f}, Recall: {recall_score(y_test, lr_preds):.4f}")

    # 4. Resampling Comparison (5-fold CV)
    print("\n--- Resampling Comparison ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'pr_auc': 'average_precision', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1', 'roc_auc': 'roc_auc'}
    
    approaches = {
        "LR Default": Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("prep", pre_lin), ("model", LogisticRegression(max_iter=1000))]),
        "LR Weighted": Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("prep", pre_lin), ("model", LogisticRegression(class_weight='balanced', max_iter=1000))]),
        "LR SMOTE": ImbPipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("prep", pre_lin), ("smote", SMOTE(random_state=42)), ("model", LogisticRegression(max_iter=1000))]),
        "RF Weighted": Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("prep", pre_tree), ("model", RandomForestClassifier(class_weight='balanced', random_state=42))]),
        "XGB Weighted": Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("prep", pre_tree), ("model", xgb.XGBClassifier(scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(), random_state=42))])
    }
    
    results = []
    for name, pipe in approaches.items():
        res = cross_validate(pipe, train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results.append({
            "Approach": name,
            "PR-AUC": f"{res['test_pr_auc'].mean():.4f} ± {res['test_pr_auc'].std():.4f}",
            "Recall": f"{res['test_recall'].mean():.4f}",
            "Precision": f"{res['test_precision'].mean():.4f}",
            "F1": f"{res['test_f1'].mean():.4f}",
            "ROC-AUC": f"{res['test_roc_auc'].mean():.4f}"
        })
        print(f"{name}: PR-AUC = {res['test_pr_auc'].mean():.4f}")
        
    df_res = pd.DataFrame(results)
    print("\n", df_res.to_string(index=False))

    # 5. Decision Tree & Gini
    print("\n--- Decision Tree ---")
    dt = DecisionTreeClassifier(random_state=42)
    dt_pipe = Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("prep", pre_tree), ("model", dt)])
    dt_pipe.fit(train, y_train)
    train_pr = pr_auc(y_train, dt_pipe.predict_proba(train)[:, 1])
    test_pr = pr_auc(y_test, dt_pipe.predict_proba(test)[:, 1])
    print(f"Unpruned DT - Train PR-AUC: {train_pr:.4f}, Test PR-AUC: {test_pr:.4f}")

    # Pruned Tree
    dt_pruned = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=42)
    dt_pruned_pipe = Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("prep", pre_tree), ("model", dt_pruned)])
    dt_pruned_pipe.fit(train, y_train)
    train_pr_p = pr_auc(y_train, dt_pruned_pipe.predict_proba(train)[:, 1])
    test_pr_p = pr_auc(y_test, dt_pruned_pipe.predict_proba(test)[:, 1])
    print(f"Pruned DT - Train PR-AUC: {train_pr_p:.4f}, Test PR-AUC: {test_pr_p:.4f}")
    
    # Gini check
    p = y_train.mean()
    gini_hand = 1 - (p**2 + (1-p)**2)
    X_tree = pre_tree.fit_transform(build_features(train, freq_counts))
    dt_raw = DecisionTreeClassifier(max_depth=1)
    dt_raw.fit(X_tree, y_train)
    assert abs(dt_raw.tree_.impurity[0] - gini_hand) < 1e-9
    print("Gini Assertion Passed!")

    # 6. Cost Threshold Sweep (XGBoost chosen)
    print("\n--- Cost Threshold Sweep ---")
    best_pipe = approaches["XGB Weighted"]
    best_pipe.fit(train, y_train)
    oof_probs = cross_validate(best_pipe, train, y_train, cv=cv, scoring='average_precision', return_estimator=False) # just to warm up
    # Get OOF predictions for threshold tuning
    from sklearn.model_selection import cross_val_predict
    oof_probs = cross_val_predict(best_pipe, train, y_train, cv=cv, method='predict_proba')[:, 1]
    
    thresholds = np.arange(0.05, 0.96, 0.01)
    costs = []
    for t in thresholds:
        preds = (oof_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, preds).ravel()
        cost = (120 * fn + 15 * fp) / len(y_train) * 1000
        costs.append(cost)
    
    best_t_idx = np.argmin(costs)
    best_threshold = thresholds[best_t_idx]
    print(f"Best Threshold: {best_threshold:.2f} (Cost: INR {costs[best_t_idx]:.2f} per 1000)")
    
    os.makedirs("models", exist_ok=True)
    with open("models/cancel_threshold.json", "w") as f:
        json.dump({"threshold": float(best_threshold)}, f)

    # 7. SHAP
    print("\n--- SHAP ---")
    X_train_trans = best_pipe.named_steps["prep"].transform(best_pipe.named_steps["feat"].transform(train))
    explainer = shap.TreeExplainer(best_pipe.named_steps["model"])
    shap_values = explainer.shap_values(X_train_trans)
    
    # Feature names
    ohe = best_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_5 = pd.Series(mean_shap, index=feature_names).nlargest(5)
    print("Top 5 Features by SHAP:\n", top_5)

    # 8. Save Model
    joblib.dump(best_pipe, "models/cancel_pipeline.joblib", compress=3)
    print("\nSaved models/cancel_pipeline.joblib and cancel_threshold.json")

if __name__ == "__main__":
    main()