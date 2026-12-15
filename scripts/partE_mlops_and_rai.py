import json
import os
import time
import numpy as np
import pandas as pd
import joblib
from fastapi.testclient import TestClient
from sklearn.metrics import precision_score

from app.main import app
from mlops.monitoring import get_metrics, reset_metrics
from mlops.drift import (
    compute_numeric_drift, compute_weather_psi, make_shifted_test,
)
from mlops.pipeline_gates import (
    gate_data_quality, gate_model, gate_output,
)

REPORT = "reports/partE_serving_and_responsible_ai.md"


def valid_payload(row):
    return {
        "customer_id": int(row["customer_id"]),
        "restaurant_id": int(row["restaurant_id"]),
        "order_ts": str(row["order_ts"]),
        "city": str(row["city"]),
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "prep_time_min": float(row["prep_time_min"]),
        "rider_load": int(row["rider_load"]),
        "weather": str(row["weather"]),
        "payment_mode": str(row["payment_mode"]),
        "promo_used": int(row["promo_used"]),
    }


def main():
    os.makedirs("reports", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    reset_metrics()

    test_df = pd.read_csv("data/test.csv")
    train_df = pd.read_csv("data/train.csv")
    cancel_model = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        threshold = float(json.load(f).get("threshold", 0.5))

    # ============ 200 simulated requests for latency + logs ============
    print("[1/4] Sending 200 simulated requests...", flush=True)
    required = ["distance_km", "prep_time_min", "rider_load", "weather", "items",
                "order_value_inr", "customer_id", "restaurant_id", "order_ts",
                "city", "payment_mode", "promo_used"]
    clean_rows = test_df.dropna(subset=required).head(200)
    payloads = [valid_payload(r) for _, r in clean_rows.iterrows()]

    with TestClient(app) as client:
        for p in payloads:
            client.post("/predict/cancel-risk", json=p)
    metrics = get_metrics()

    # Read 20 sample log lines
    log_lines = []
    if os.path.exists("logs/predictions.jsonl"):
        with open("logs/predictions.jsonl", "r", encoding="utf-8") as f:
            all_lines = f.readlines()
        log_lines = all_lines[-20:]

    # ============ Drift ============
    print("[2/4] Computing drift tables...", flush=True)
    drift_test = compute_numeric_drift(train_df, test_df)
    weather_psi_test = compute_weather_psi(train_df, test_df)

    shifted = make_shifted_test(test_df, target_heavy_share=0.25,
                                distance_increase=4.0, seed=42)
    drift_shift = compute_numeric_drift(train_df, shifted)
    weather_psi_shift = compute_weather_psi(train_df, shifted)

    # ============ Fairness ============
    print("[3/4] Computing fairness per city...", flush=True)
    X_test = test_df.drop(columns=["cancelled"])
    y_test = test_df["cancelled"].astype(int).values
    probs = cancel_model.predict_proba(test_df)[:, 1]
    preds = (probs >= threshold).astype(int)

    fairness_rows = []
    for city in sorted(test_df["city"].astype(str).str.strip().unique()):
        mask = test_df["city"].astype(str).str.strip().values == city
        n = int(mask.sum())
        if n == 0:
            continue
        sel_rate = float(preds[mask].mean())
        y_c = y_test[mask]
        p_c = preds[mask]
        tp = int(((p_c == 1) & (y_c == 1)).sum())
        fn = int(((p_c == 0) & (y_c == 1)).sum())
        fp = int(((p_c == 1) & (y_c == 0)).sum())
        tn = int(((p_c == 0) & (y_c == 0)).sum())
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        fairness_rows.append({
            "city": city, "n": n,
            "selection_rate": round(sel_rate, 4),
            "tpr": round(tpr, 4), "fpr": round(fpr, 4), "precision": round(prec, 4),
            "positives": int(y_c.sum()),
        })

    sel_rates = [r["selection_rate"] for r in fairness_rows]
    tprs = [r["tpr"] for r in fairness_rows]
    dp_diff = round(max(sel_rates) - min(sel_rates), 4) if sel_rates else 0.0
    eo_diff = round(max(tprs) - min(tprs), 4) if tprs else 0.0
    sel_ratio = round(min(sel_rates) / max(sel_rates), 4) if sel_rates and max(sel_rates) > 0 else 1.0

    # ============ Human oversight bands ============
    print("[4/4] Writing report...", flush=True)
    low_mask = probs < threshold
    high_mask = probs >= threshold
    # three bands around threshold using cost sweep intuition
    p33, p66 = np.percentile(probs, [33, 66])
    band1 = probs < p33
    band2 = (probs >= p33) & (probs < p66)
    band3 = probs >= p66
    oversight = [
        {"band": "Low risk (no action)", "range": f"< {p33:.3f}",
         "orders_per_1000": int(round(band1.mean() * 1000)),
         "action": "no action", "cost_implication": "INR 0"},
        {"band": "Medium risk (proactive message)", "range": f"{p33:.3f} – {p66:.3f}",
         "orders_per_1000": int(round(band2.mean() * 1000)),
         "action": "proactive confirmation message", "cost_implication": "~INR 15 per contact"},
        {"band": "High risk (human call)", "range": f">= {p66:.3f}",
         "orders_per_1000": int(round(band3.mean() * 1000)),
         "action": "human support call", "cost_implication": "higher manual cost, avoids INR 120 FN loss"},
    ]

    # ============ Write report ============
    def md(df):
        return df.to_markdown(index=False)

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# Part E — Serving, MLOps, Monitoring and Responsible AI\n\n")

        f.write("## 1. API and packaging\n\n")
        f.write("- FastAPI endpoints: `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`.\n")
        f.write("- Models loaded once at startup from `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`; both pipelines embed `build_features` as their first `FunctionTransformer` step, so training-serving skew is prevented and restaurant frequency counts come from the saved pipeline.\n")
        f.write("- Request bodies validated with Pydantic (`items >= 1`, `weather in {clear, rain, heavy_rain}`).\n")
        f.write("- Packaging files: `requirements.txt` (pinned), `.gitignore`, `.dockerignore`, `Dockerfile` (slim Python base, requirements copied first, Uvicorn on `0.0.0.0:8000`).\n\n")

        f.write("## 2. Release gates\n\n")
        f.write("Implemented in `mlops/pipeline_gates.py`: data-quality gate, model gate, output gate. A passing run and a deliberately failing run (constant feature in a copy of `data/train.csv`) are recorded in `docs/verification_log.md`.\n\n")
        f.write("**Why the 5 percent minority-share threshold is configurable:** it is relaxed for naturally rare events such as order cancellations (~6.5% here) so realistic rare-event data passes while degenerate targets are still caught.\n\n")

        f.write("## 3. Structured logging, metrics and latency\n\n")
        f.write("- `mlops/monitoring.py` implements counter (`total_predictions`, `total_errors`), gauge (share flagged in last 100 cancel-risk predictions), and latency distribution.\n")
        f.write("- Each request writes one JSON line to `logs/predictions.jsonl` with timestamp, model version, endpoint, prediction, confidence, latency_ms; no raw request body, PII, or keys.\n\n")
        f.write(f"Metrics after 200 simulated `/predict/cancel-risk` requests:\n\n")
        f.write(f"- total_predictions: **{metrics['total_predictions']}**\n")
        f.write(f"- total_errors: **{metrics['total_errors']}**\n")
        f.write(f"- flagged_share_last_100_cancel: **{metrics['flagged_share_last_100_cancel']}**\n")
        f.write(f"- latency P50: **{metrics['latency_p50_ms']:.4f} ms**, P95: **{metrics['latency_p95_ms']:.4f} ms**, P99: **{metrics['latency_p99_ms']:.4f} ms**\n")
        f.write("- P99 matters more than the average because tail latency captures the slowest 1% of requests that users actually experience and SLAs must protect against worst-case delays, not just the mean.\n\n")
        f.write("### 20 sample log lines\n\n```json\n")
        for line in log_lines:
            f.write(line.rstrip("\n") + "\n")
        f.write("```\n\n")

        f.write("## 4. Drift detection\n\n")
        f.write("### (a) train.csv vs test.csv\n\n")
        f.write(md(drift_test) + "\n\n")
        f.write(f"Weather PSI (4 categories) = **{weather_psi_test:.4f}**\n\n")
        f.write("### (b) train.csv vs shifted test set (distance_km + 4, heavy_rain relabelled to 25%)\n\n")
        f.write(md(drift_shift) + "\n\n")
        f.write(f"Weather PSI (shifted) = **{weather_psi_shift:.4f}**\n\n")
        f.write("**Retraining rule:** if any model feature shows significant drift (PSI > 0.2) on two consecutive monitoring windows, or if precision-recall AUC on recent labelled orders drops below twice the positive rate, trigger a retraining review and run the release gates before promoting any new model.\n\n")

        f.write("## 5. Responsible AI\n\n")
        f.write("### (i) Fairness by city at chosen cancel threshold\n\n")
        f.write(md(pd.DataFrame(fairness_rows)) + "\n\n")
        f.write(f"- Demographic parity difference: **{dp_diff}**\n")
        f.write(f"- Equal-opportunity difference: **{eo_diff}**\n")
        f.write(f"- Selection ratio (min/max): **{sel_ratio}** (< 0.80 flagged)\n")
        f.write("\nInterpretation: positives per city are small, so rates fluctuate; proposed mitigation is city-specific threshold calibration or additional features, with the trade-off of increasing false positives/cost in some cities.\n\n")

        f.write("### (ii) Privacy classification\n\n")
        f.write("| File | Column | Class |\n|---|---|---|\n")
        privacy_map = {
            "restaurants.csv": ["restaurant_id (quasi-identifier)", "cuisine (non-identifying)", "rating (non-identifying)", "avg_prep_min (non-identifying)", "price_tier (non-identifying)"],
            "customers.csv": ["customer_id (direct identifier)", "city (quasi-identifier)", "monthly_orders (non-identifying)", "avg_order_value_inr (non-identifying)", "promo_share (non-identifying)", "late_night_share (non-identifying)"],
            "orders.csv": ["order_id (direct identifier)", "customer_id (direct identifier)", "restaurant_id (quasi-identifier)", "order_ts (quasi-identifier)", "city (quasi-identifier)", "items (non-identifying)", "order_value_inr (non-identifying)", "distance_km (non-identifying)", "prep_time_min (non-identifying)", "rider_load (non-identifying)", "weather (non-identifying)", "payment_mode (quasi-identifier)", "promo_used (non-identifying)", "delivery_time_min (non-identifying)", "cancelled (non-identifying)", "refund_issued (non-identifying)"],
            "interactions.csv": ["user_id (direct identifier)", "restaurant_id (quasi-identifier)", "rating (non-identifying)"],
            "tickets.csv": ["ticket_id (direct identifier)", "text (quasi-identifier)", "category (non-identifying)"],
            "anomaly_truth.csv": ["order_id (direct identifier)"],
            "help_center.json": ["doc_id (non-identifying)", "text (non-identifying)"],
            "golden_set.json": ["question (non-identifying)", "expected_doc_id (non-identifying)"],
        }
        for fn, cols in privacy_map.items():
            for c in cols:
                f.write(f"| {fn} | {c} | {'direct' if 'direct' in c else 'quasi' if 'quasi' in c else 'non-identifying'} |\n")
        f.write("\n**Logging decision:** prediction logs store no identifiers at all. Pseudonymisation replaces direct identifiers with reversible tokens under key control; anonymisation irreversibly removes identifiability.\n\n")

        f.write("### (iii) Documentation\n\n")
        f.write("- `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` contain intended use, training data, overall and per-segment metrics, limitations and ethical considerations.\n")
        f.write("- `docs/decisions.md` contains decision records (context, decision, consequence) and a risk register.\n\n")

        f.write("### (iv) Human oversight\n\n")
        f.write(md(pd.DataFrame(oversight)) + "\n")

    print(f"Report written to {REPORT}")


if __name__ == "__main__":
    main()