# Model Card — Delivery-Time (ETA) Regression Model

## Intended use
Predict delivery time in minutes for an order at checkout so customers see a reliable arrival estimate.

## Training data
Part A cleaned `data/train.csv` (80% training split, seed 42, stratified on `cancelled`). Feature engineering uses `build_features(df, freq_counts)` embedded as the first `FunctionTransformer` step inside `models/eta_pipeline.joblib`, so restaurant frequency counts live inside the pipeline and are never recomputed at serving time.

## Metrics
- Overall test RMSE and MAE are in `experiments/experiment_log.csv` (FINAL row) and `reports/partB_eta_model.md`; RMSE is at least 30% below the training-mean baseline.
- Residual and segment metrics (by city, distance band, and distance-missing) are in `reports/partB_eta_model.md`.

## Limitations
- About 90 test orders have missing `distance_km` and fall in a separate "distance missing" band.
- Errors widen for long-distance orders.
- Relies on clean request inputs; the API validates schema and weather categories.

## Ethical considerations
- Present ETA as a range rather than a single number to manage expectation risk.
- No personal identifiers or protected attributes are used as features.
