# Zomato Order Intelligence Platform

A reproducible, production-minded capstone system covering data cleaning and auditing (Part A), delivery-time and cancellation-risk modelling with a PyTorch challenger (Part B), customer segmentation, anomaly detection, and item-based recommendation (Part C), a retrieval-augmented support assistant with guardrails and evaluation (Part D), and a FastAPI service with MLOps gates, monitoring, drift detection and responsible-AI documentation (Part E).

## Repository layout
- `data/` : generated data (`generate_data.py`, CSV and JSON files)
- `src/` : reusable feature/cleaning modules
- `scripts/` : one runnable script per Part
- `models/` : saved pipelines (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`)
- `prompts/` : Part D prompt templates
- `guardrails/` : input and output guardrails
- `app/` : FastAPI service (`app/main.py`) and Part D modules
- `mlops/` : release gates, monitoring and drift detection
- `tests/` : API checks
- `reports/` : Markdown reports for Parts A–E
- `docs/` : verification log, model cards and decision records

## Reproduction commands (run from repo root with venv activated)
```powershell
python -m scripts.partA_clean_and_audit
python -m scripts.partB_eta
python -m scripts.partB_cancel
python -m scripts.partB_neural
python -m scripts.partC_customer_intelligence
python -m scripts.partD_build_index
python -m scripts.partD_evaluate
python -m tests.api_checks
python -m mlops.pipeline_gates
python -m scripts.partE_mlops_and_rai