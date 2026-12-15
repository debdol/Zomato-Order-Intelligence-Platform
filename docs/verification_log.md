# Part E Verification Log

## 1. API checks (python -m tests.api_checks)
Max ETA diff (API vs offline): 0.000e+00
Max cancel prob diff (API vs offline, rounded): 4.428e-07
API checks PASSED
{
  "total_predictions": 12,
  "total_errors": 0,
  "flagged_share_last_100_cancel": 0.4,
  "latency_p50_ms": 13.3719,
  "latency_p95_ms": 46.3473,
  "latency_p99_ms": 46.3473,
  "latency_count": 12
}

## 2. Release gates - passing run (python -m mlops.pipeline_gates)
DATA QUALITY GATE PASSED
   ETA RMSE 5.0774 <= 70% baseline 14.7491
   cancel PR-AUC 0.2497 >= 2x positive rate 0.1313
MODEL GATE PASSED
OUTPUT GATE PASSED (no predictions supplied)
Exit code: 0

## 3. Release gates - deliberately failing run (python -m mlops.pipeline_gates data/train_bad.csv)
GATE FAILED:
 - constant feature detected: distance_km
   ETA RMSE 5.0774 <= 70% baseline 14.7491
   cancel PR-AUC 0.2497 >= 2x positive rate 0.1313
MODEL GATE PASSED
OUTPUT GATE PASSED (no predictions supplied)
Exit code: 1

## 4. MLOps, monitoring and responsible AI (python -m scripts.partE_mlops_and_rai)
[1/4] Sending 200 simulated requests...
[2/4] Computing drift tables...
[3/4] Computing fairness per city...
[4/4] Writing report...
Report written to reports/partE_serving_and_responsible_ai.md

### 20 sample log lines from logs/predictions.jsonl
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

## 5. Packaging and container status
Docker is not installed on this machine (docker --version returns CommandNotFoundException). Dockerfile and .dockerignore are committed for grading by reading. The API was run locally with:
uvicorn app.main:app --host 0.0.0.0 --port 8000
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:62042 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:53479 - "GET /info HTTP/1.1" 200 OK

curl.exe http://localhost:8000/health returned {"status":"ok"}
