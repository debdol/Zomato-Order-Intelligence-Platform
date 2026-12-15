# Part E — Serving, MLOps, Monitoring and Responsible AI

## 1. API and packaging

- FastAPI endpoints: `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`.
- Models loaded once at startup from `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`; both pipelines embed `build_features` as their first `FunctionTransformer` step, so training-serving skew is prevented and restaurant frequency counts come from the saved pipeline.
- Request bodies validated with Pydantic (`items >= 1`, `weather in {clear, rain, heavy_rain}`).
- Packaging files: `requirements.txt` (pinned), `.gitignore`, `.dockerignore`, `Dockerfile` (slim Python base, requirements copied first, Uvicorn on `0.0.0.0:8000`).

## 2. Release gates

Implemented in `mlops/pipeline_gates.py`: data-quality gate, model gate, output gate. A passing run and a deliberately failing run (constant feature in a copy of `data/train.csv`) are recorded in `docs/verification_log.md`.

**Why the 5 percent minority-share threshold is configurable:** it is relaxed for naturally rare events such as order cancellations (~6.5% here) so realistic rare-event data passes while degenerate targets are still caught.

## 3. Structured logging, metrics and latency

- `mlops/monitoring.py` implements counter (`total_predictions`, `total_errors`), gauge (share flagged in last 100 cancel-risk predictions), and latency distribution.
- Each request writes one JSON line to `logs/predictions.jsonl` with timestamp, model version, endpoint, prediction, confidence, latency_ms; no raw request body, PII, or keys.

Metrics after 200 simulated `/predict/cancel-risk` requests:

- total_predictions: **200**
- total_errors: **0**
- flagged_share_last_100_cancel: **0.21**
- latency P50: **14.3519 ms**, P95: **21.0067 ms**, P99: **33.6317 ms**
- P99 matters more than the average because tail latency captures the slowest 1% of requests that users actually experience and SLAs must protect against worst-case delays, not just the mean.

### 20 sample log lines

```json
{"timestamp": "2026-12-15T19:28:15.805912+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.10441513359546661, "flag": 0}, "confidence": 0.104415, "latency_ms": 16.6139}
{"timestamp": "2026-12-15T19:28:15.826946+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.024405833333730698, "flag": 0}, "confidence": 0.024406, "latency_ms": 16.9595}
{"timestamp": "2026-12-15T19:28:15.848069+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0010888116667047143, "flag": 0}, "confidence": 0.001089, "latency_ms": 17.3793}
{"timestamp": "2026-12-15T19:28:15.868224+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.43606796860694885, "flag": 1}, "confidence": 0.436068, "latency_ms": 16.3853}
{"timestamp": "2026-12-15T19:28:15.889056+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.015708206221461296, "flag": 0}, "confidence": 0.015708, "latency_ms": 16.7575}
{"timestamp": "2026-12-15T19:28:15.910113+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.8087590932846069, "flag": 1}, "confidence": 0.808759, "latency_ms": 16.9991}
{"timestamp": "2026-12-15T19:28:15.930765+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.012551579624414444, "flag": 0}, "confidence": 0.012552, "latency_ms": 16.4362}
{"timestamp": "2026-12-15T19:28:15.951002+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.9252081513404846, "flag": 1}, "confidence": 0.925208, "latency_ms": 16.4093}
{"timestamp": "2026-12-15T19:28:15.970183+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011143052019178867, "flag": 0}, "confidence": 0.011143, "latency_ms": 15.5373}
{"timestamp": "2026-12-15T19:28:15.988945+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.029392631724476814, "flag": 0}, "confidence": 0.029393, "latency_ms": 15.1004}
{"timestamp": "2026-12-15T19:28:16.008869+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.012589198537170887, "flag": 0}, "confidence": 0.012589, "latency_ms": 16.2074}
{"timestamp": "2026-12-15T19:28:16.027762+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0698624923825264, "flag": 0}, "confidence": 0.069862, "latency_ms": 14.992}
{"timestamp": "2026-12-15T19:28:16.046229+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.004754805006086826, "flag": 0}, "confidence": 0.004755, "latency_ms": 14.7592}
{"timestamp": "2026-12-15T19:28:16.064720+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011159583926200867, "flag": 0}, "confidence": 0.01116, "latency_ms": 14.4582}
{"timestamp": "2026-12-15T19:28:16.084111+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0025479174219071865, "flag": 0}, "confidence": 0.002548, "latency_ms": 16.1342}
{"timestamp": "2026-12-15T19:28:16.101085+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.2933758497238159, "flag": 1}, "confidence": 0.293376, "latency_ms": 13.6214}
{"timestamp": "2026-12-15T19:28:16.119280+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.04103320091962814, "flag": 0}, "confidence": 0.041033, "latency_ms": 14.9987}
{"timestamp": "2026-12-15T19:28:16.137386+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.04571794345974922, "flag": 0}, "confidence": 0.045718, "latency_ms": 14.3519}
{"timestamp": "2026-12-15T19:28:16.154303+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.013251496478915215, "flag": 0}, "confidence": 0.013251, "latency_ms": 13.5235}
{"timestamp": "2026-12-15T19:28:16.171318+00:00", "model_version": "partB-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0058145406655967236, "flag": 0}, "confidence": 0.005815, "latency_ms": 14.0026}
```

## 4. Drift detection

### (a) train.csv vs test.csv

| feature         | is_model_feature   |   ks_stat |   ks_pvalue |    psi |   bins_used | status   |
|:----------------|:-------------------|----------:|------------:|-------:|------------:|:---------|
| items           | yes                |    0.008  |    0.99962  | 0.0007 |           6 | no drift |
| order_value_inr | yes                |    0.0133 |    0.886114 | 0.0017 |          10 | no drift |
| distance_km     | yes                |    0.0142 |    0.847073 | 0.0031 |          10 | no drift |
| prep_time_min   | no                 |    0.0144 |    0.832381 | 0.003  |          10 | no drift |
| rider_load      | no                 |    0.0048 |    1        | 0.0009 |           5 | no drift |
| promo_used      | yes                |    0.008  |    0.99962  | 0      |           1 | no drift |

Weather PSI (4 categories) = **0.0007**

### (b) train.csv vs shifted test set (distance_km + 4, heavy_rain relabelled to 25%)

| feature         | is_model_feature   |   ks_stat |   ks_pvalue |    psi |   bins_used | status            |
|:----------------|:-------------------|----------:|------------:|-------:|------------:|:------------------|
| items           | yes                |    0.008  |    0.99962  | 0.0007 |           6 | no drift          |
| order_value_inr | yes                |    0.0133 |    0.886114 | 0.0017 |          10 | no drift          |
| distance_km     | yes                |    0.6178 |    0        | 4.8788 |          10 | significant drift |
| prep_time_min   | no                 |    0.0144 |    0.832381 | 0.003  |          10 | no drift          |
| rider_load      | no                 |    0.0048 |    1        | 0.0009 |           5 | no drift          |
| promo_used      | yes                |    0.008  |    0.99962  | 0      |           1 | no drift          |

Weather PSI (shifted) = **0.2328**

**Retraining rule:** if any model feature shows significant drift (PSI > 0.2) on two consecutive monitoring windows, or if precision-recall AUC on recent labelled orders drops below twice the positive rate, trigger a retraining review and run the release gates before promoting any new model.

## 5. Responsible AI

### (i) Fairness by city at chosen cancel threshold

| city      |   n |   selection_rate |    tpr |    fpr |   precision |   positives |
|:----------|----:|-----------------:|-------:|-------:|------------:|------------:|
| Bengaluru | 518 |           0.2104 | 0.4242 | 0.1959 |      0.1284 |          33 |
| Delhi     | 450 |           0.1689 | 0.6    | 0.1435 |      0.1974 |          25 |
| Hyderabad | 426 |           0.1737 | 0.5172 | 0.1486 |      0.2027 |          29 |
| Mumbai    | 525 |           0.2171 | 0.6552 | 0.1915 |      0.1667 |          29 |
| Pune      | 473 |           0.1839 | 0.439  | 0.1597 |      0.2069 |          41 |

- Demographic parity difference: **0.0482**
- Equal-opportunity difference: **0.231**
- Selection ratio (min/max): **0.778** (< 0.80 flagged)

Interpretation: positives per city are small, so rates fluctuate; proposed mitigation is city-specific threshold calibration or additional features, with the trade-off of increasing false positives/cost in some cities.

### (ii) Privacy classification

| File | Column | Class |
|---|---|---|
| restaurants.csv | restaurant_id (quasi-identifier) | quasi |
| restaurants.csv | cuisine (non-identifying) | non-identifying |
| restaurants.csv | rating (non-identifying) | non-identifying |
| restaurants.csv | avg_prep_min (non-identifying) | non-identifying |
| restaurants.csv | price_tier (non-identifying) | non-identifying |
| customers.csv | customer_id (direct identifier) | direct |
| customers.csv | city (quasi-identifier) | quasi |
| customers.csv | monthly_orders (non-identifying) | non-identifying |
| customers.csv | avg_order_value_inr (non-identifying) | non-identifying |
| customers.csv | promo_share (non-identifying) | non-identifying |
| customers.csv | late_night_share (non-identifying) | non-identifying |
| orders.csv | order_id (direct identifier) | direct |
| orders.csv | customer_id (direct identifier) | direct |
| orders.csv | restaurant_id (quasi-identifier) | quasi |
| orders.csv | order_ts (quasi-identifier) | quasi |
| orders.csv | city (quasi-identifier) | quasi |
| orders.csv | items (non-identifying) | non-identifying |
| orders.csv | order_value_inr (non-identifying) | non-identifying |
| orders.csv | distance_km (non-identifying) | non-identifying |
| orders.csv | prep_time_min (non-identifying) | non-identifying |
| orders.csv | rider_load (non-identifying) | non-identifying |
| orders.csv | weather (non-identifying) | non-identifying |
| orders.csv | payment_mode (quasi-identifier) | quasi |
| orders.csv | promo_used (non-identifying) | non-identifying |
| orders.csv | delivery_time_min (non-identifying) | non-identifying |
| orders.csv | cancelled (non-identifying) | non-identifying |
| orders.csv | refund_issued (non-identifying) | non-identifying |
| interactions.csv | user_id (direct identifier) | direct |
| interactions.csv | restaurant_id (quasi-identifier) | quasi |
| interactions.csv | rating (non-identifying) | non-identifying |
| tickets.csv | ticket_id (direct identifier) | direct |
| tickets.csv | text (quasi-identifier) | quasi |
| tickets.csv | category (non-identifying) | non-identifying |
| anomaly_truth.csv | order_id (direct identifier) | direct |
| help_center.json | doc_id (non-identifying) | non-identifying |
| help_center.json | text (non-identifying) | non-identifying |
| golden_set.json | question (non-identifying) | non-identifying |
| golden_set.json | expected_doc_id (non-identifying) | non-identifying |

**Logging decision:** prediction logs store no identifiers at all. Pseudonymisation replaces direct identifiers with reversible tokens under key control; anonymisation irreversibly removes identifiability.

### (iii) Documentation

- `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` contain intended use, training data, overall and per-segment metrics, limitations and ethical considerations.
- `docs/decisions.md` contains decision records (context, decision, consequence) and a risk register.

### (iv) Human oversight

| band                            | range         |   orders_per_1000 | action                         | cost_implication                           |
|:--------------------------------|:--------------|------------------:|:-------------------------------|:-------------------------------------------|
| Low risk (no action)            | < 0.014       |               330 | no action                      | INR 0                                      |
| Medium risk (proactive message) | 0.014 – 0.073 |               330 | proactive confirmation message | ~INR 15 per contact                        |
| High risk (human call)          | >= 0.073      |               340 | human support call             | higher manual cost, avoids INR 120 FN loss |
