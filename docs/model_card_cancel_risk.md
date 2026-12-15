# Model Card — Cancellation-Risk Classifier

## Intended use
Flag orders at order time that are likely to be cancelled so operations can proactively confirm or intervene.

## Training data
Part A `data/train.csv` (80/20 split, seed 42, stratified on `cancelled`). Leak-free feature set excludes `refund_issued` and `delivery_time_min`; availability decisions for `prep_time_min` and `rider_load` follow Part B Stage 1. Preprocessing and model are saved in `models/cancel_pipeline.joblib`; the business-cost threshold is saved in `models/cancel_threshold.json`.

## Metrics
- Test precision-recall AUC, recall, precision, and cost per 1,000 orders: `reports/partB_cancel_risk.md`.
- Per-city fairness at the chosen threshold: `reports/partE_serving_and_responsible_ai.md`.

## Limitations
- The positive class is rare (~6.5%), so precision at practical thresholds is modest; flags are for supportive proactive outreach only.
- Small positive counts per city make per-city rates noisy.
- Business costs (INR 120 false negative, INR 15 false positive) are assumptions and should be revisited.

## Ethical considerations
- Never use cancellation flags to penalise customers.
- Monitor demographic parity difference, equal-opportunity difference, and selection ratio; recalibrate if selection ratio < 0.80.
