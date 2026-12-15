import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from threading import Lock

LOG_DIR = "logs"
LOG_PATH = os.path.join(LOG_DIR, "predictions.jsonl")
os.makedirs(LOG_DIR, exist_ok=True)

_LOCK = Lock()
_TOTAL_PREDICTIONS = 0
_TOTAL_ERRORS = 0
_RECENT_CANCEL_FLAGS = deque(maxlen=100)
_LATENCIES_MS = deque(maxlen=1000)


def record_prediction(endpoint: str, model_version: str, prediction: dict,
                      confidence: float, latency_ms: float) -> None:
    """
    Structured JSON line log + in-process metrics.
    Never logs raw request body, personal data, or keys.
    """
    global _TOTAL_PREDICTIONS
    with _LOCK:
        _TOTAL_PREDICTIONS += 1
        if endpoint == "/predict/cancel-risk" and isinstance(prediction, dict):
            _RECENT_CANCEL_FLAGS.append(int(prediction.get("flag", 0)))
        _LATENCIES_MS.append(float(latency_ms))
        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")


def record_error() -> None:
    global _TOTAL_ERRORS
    with _LOCK:
        _TOTAL_ERRORS += 1


def get_metrics() -> dict:
    with _LOCK:
        total = _TOTAL_PREDICTIONS
        errors = _TOTAL_ERRORS
        gauge = (sum(_RECENT_CANCEL_FLAGS) / len(_RECENT_CANCEL_FLAGS)) if _RECENT_CANCEL_FLAGS else 0.0
        lat = list(_LATENCIES_MS)
    if lat:
        lat_sorted = sorted(lat)
        p50 = lat_sorted[int(0.50 * (len(lat_sorted) - 1))]
        p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
        p99 = lat_sorted[int(0.99 * (len(lat_sorted) - 1))]
    else:
        p50 = p95 = p99 = 0.0
    return {
        "total_predictions": total,
        "total_errors": errors,
        "flagged_share_last_100_cancel": round(gauge, 4),
        "latency_p50_ms": round(p50, 4),
        "latency_p95_ms": round(p95, 4),
        "latency_p99_ms": round(p99, 4),
        "latency_count": len(lat),
    }


def reset_metrics() -> None:
    global _TOTAL_PREDICTIONS, _TOTAL_ERRORS
    with _LOCK:
        _TOTAL_PREDICTIONS = 0
        _TOTAL_ERRORS = 0
        _RECENT_CANCEL_FLAGS.clear()
        _LATENCIES_MS.clear()