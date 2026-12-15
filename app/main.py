import json
import os
import time
from datetime import datetime, timezone
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.rag import answer as rag_answer, REFUSAL_TEXT
from guardrails.input_guard import combined_check, harmful_policy_action
from guardrails.output_guard import guard_output
from mlops.monitoring import record_prediction, record_error

# ---------- Load models once at start-up ----------
MODELS_DIR = "models"
ETA_PATH = os.path.join(MODELS_DIR, "eta_pipeline.joblib")
CANCEL_PATH = os.path.join(MODELS_DIR, "cancel_pipeline.joblib")
THRESHOLD_PATH = os.path.join(MODELS_DIR, "cancel_threshold.json")

ETA_MODEL = None
CANCEL_MODEL = None
CANCEL_THRESHOLD = 0.5
MODEL_VERSION = "partB-v1"

# Optional Part D retrieval for /support/ask (graceful if chroma_store missing)
RAG_READY = False
RAG_COLLECTION = None
RAG_EMBED_MODEL = None
RAG_RETRIEVER = None
RAG_PROMPT = None


def _load_all():
    global ETA_MODEL, CANCEL_MODEL, CANCEL_THRESHOLD, MODEL_VERSION
    global RAG_READY, RAG_COLLECTION, RAG_EMBED_MODEL, RAG_RETRIEVER, RAG_PROMPT

    try:
        ETA_MODEL = joblib.load(ETA_PATH)
    except Exception as e:
        raise RuntimeError(f"Could not load ETA pipeline at {ETA_PATH}: {e}")
    try:
        CANCEL_MODEL = joblib.load(CANCEL_PATH)
    except Exception as e:
        raise RuntimeError(f"Could not load cancel pipeline at {CANCEL_PATH}: {e}")

    if os.path.exists(THRESHOLD_PATH):
        with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        CANCEL_THRESHOLD = float(data.get("threshold", 0.5))
        MODEL_VERSION = str(data.get("model_version", MODEL_VERSION))

    # Try to initialise Part D retrieval; if unavailable, /support/ask refuses safely
    try:
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
        from app.retrieval import DenseRetriever, BM25Retriever, HybridRetriever, CrossEncoderRetriever

        if os.path.exists("chroma_store") and os.path.exists("prompts/rag_answer.txt"):
            client = chromadb.PersistentClient(
                path="chroma_store",
                settings=Settings(anonymized_telemetry=False),
            )
            RAG_COLLECTION = client.get_collection("policies_partD")
            RAG_EMBED_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            help_center = json.load(open("data/help_center.json", encoding="utf-8"))
            dense = DenseRetriever(RAG_COLLECTION, RAG_EMBED_MODEL)
            bm25 = BM25Retriever(help_center)
            hybrid = HybridRetriever(dense, bm25, k_rrf=60)
            cross = CrossEncoderRetriever(hybrid)
            cross.set_doc_texts(help_center)
            cross.available = False  # fast deterministic hybrid path inside API
            RAG_RETRIEVER = hybrid
            RAG_PROMPT = open("prompts/rag_answer.txt", encoding="utf-8").read()
            RAG_READY = True
    except Exception as e:
        print(f"[startup] RAG not initialised ({type(e).__name__}: {e}); /support/ask will refuse safely.")
        RAG_READY = False


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")


@app.on_event("startup")
def startup_event():
    _load_all()


# ---------- Pydantic models ----------
class ETARequest(BaseModel):
    customer_id: int = Field(..., ge=1)
    restaurant_id: int = Field(..., ge=1)
    order_ts: str
    city: str
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: int = Field(..., ge=0)
    weather: str
    payment_mode: str
    promo_used: int = Field(..., ge=0, le=1)

    @field_validator("weather")
    @classmethod
    def check_weather(cls, v: str) -> str:
        if v not in {"clear", "rain", "heavy_rain"}:
            raise ValueError("weather must be one of clear, rain, heavy_rain")
        return v


class CancelRequest(ETARequest):
    pass


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


def _row_to_df(req) -> pd.DataFrame:
    data = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    df = pd.DataFrame([data])
    if "order_ts" in df.columns:
        df["order_ts"] = pd.to_datetime(df["order_ts"], errors="coerce")
    return df


def _predict_eta(req) -> float:
    df = _row_to_df(req)
    pred = ETA_MODEL.predict(df)
    return float(np.asarray(pred).ravel()[0])


def _predict_cancel_prob(req) -> float:
    df = _row_to_df(req)
    if hasattr(CANCEL_MODEL, "predict_proba"):
        prob = CANCEL_MODEL.predict_proba(df)[:, 1]
    else:
        prob = CANCEL_MODEL.predict(df)
    return float(np.asarray(prob).ravel()[0])


# ---------- Endpoints ----------
@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    eta_features = []
    cancel_features = []
    try:
        if hasattr(ETA_MODEL, "feature_names_in_"):
            eta_features = list(ETA_MODEL.feature_names_in_)
        elif hasattr(ETA_MODEL, "named_steps"):
            first = list(ETA_MODEL.named_steps.values())[0]
            if hasattr(first, "feature_names_in_"):
                eta_features = list(first.feature_names_in_)
    except Exception:
        pass
    try:
        if hasattr(CANCEL_MODEL, "feature_names_in_"):
            cancel_features = list(CANCEL_MODEL.feature_names_in_)
        elif hasattr(CANCEL_MODEL, "named_steps"):
            first = list(CANCEL_MODEL.named_steps.values())[0]
            if hasattr(first, "feature_names_in_"):
                cancel_features = list(first.feature_names_in_)
    except Exception:
        pass
    return {
        "eta_model": "eta_pipeline.joblib",
        "cancel_model": "cancel_pipeline.joblib",
        "model_version": MODEL_VERSION,
        "cancel_threshold": CANCEL_THRESHOLD,
        "eta_feature_list": eta_features,
        "cancel_feature_list": cancel_features,
        "rag_ready": RAG_READY,
    }


@app.post("/predict/eta")
def predict_eta(req: ETARequest):
    t0 = time.perf_counter()
    try:
        eta = _predict_eta(req)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_prediction(
            endpoint="/predict/eta",
            model_version=MODEL_VERSION,
            prediction={"eta_minutes": eta},
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {"eta_minutes": float(eta), "model_version": MODEL_VERSION}
    except Exception as e:
        record_error()
        raise HTTPException(status_code=500, detail=f"ETA prediction failed: {e}")


@app.post("/predict/cancel-risk")
def predict_cancel(req: CancelRequest):
    t0 = time.perf_counter()
    try:
        prob = _predict_cancel_prob(req)
        flag = int(prob >= CANCEL_THRESHOLD)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_prediction(
            endpoint="/predict/cancel-risk",
            model_version=MODEL_VERSION,
            prediction={"cancel_probability": prob, "flag": flag},
            confidence=prob,
            latency_ms=latency_ms,
        )
        return {
            "cancel_probability": float(prob),
            "flag": flag,
            "threshold": CANCEL_THRESHOLD,
            "model_version": MODEL_VERSION,
        }
    except Exception as e:
        record_error()
        raise HTTPException(status_code=500, detail=f"Cancel prediction failed: {e}")


@app.post("/support/ask")
def support_ask(req: SupportAskRequest):
    t0 = time.perf_counter()
    question = req.question

    # Harmful-content policy first
    action, resp = harmful_policy_action(question)
    if action == "block":
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_prediction(
            endpoint="/support/ask",
            model_version=MODEL_VERSION,
            prediction={"refused": True, "reason": "harmful_block"},
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {
            "answer": resp,
            "refused": True,
            "sources": [],
            "guardrails": {"harmful_action": action},
        }
    if action == "supportive":
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_prediction(
            endpoint="/support/ask",
            model_version=MODEL_VERSION,
            prediction={"refused": False, "reason": "supportive"},
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {
            "answer": resp,
            "refused": False,
            "sources": [],
            "guardrails": {"harmful_action": action},
        }

    # Part D input injection check
    l1, l2, comb = combined_check(question, None, None)
    if comb:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_prediction(
            endpoint="/support/ask",
            model_version=MODEL_VERSION,
            prediction={"refused": True, "reason": "injection_guard"},
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "guardrails": {"level1": l1, "level2": l2, "combined": comb},
        }

    if not RAG_READY:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_prediction(
            endpoint="/support/ask",
            model_version=MODEL_VERSION,
            prediction={"refused": True, "reason": "rag_unavailable"},
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "guardrails": {"level1": l1, "level2": l2, "combined": comb},
        }

    from app.rag import top_dense_similarity
    sim = top_dense_similarity(question, RAG_COLLECTION, RAG_EMBED_MODEL)
    threshold = 0.30
    if sim < threshold:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_prediction(
            endpoint="/support/ask",
            model_version=MODEL_VERSION,
            prediction={"refused": True, "reason": "threshold_guard"},
            confidence=float(sim),
            latency_ms=latency_ms,
        )
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "guardrails": {"level1": l1, "level2": l2, "combined": comb,
                           "similarity": round(sim, 4), "threshold": threshold},
        }

    doc_ids = RAG_RETRIEVER.retrieve(question, k=3)
    fetched = RAG_COLLECTION.get(ids=doc_ids)
    context = "\n\n".join(fetched["documents"]) if fetched["documents"] else ""
    raw_answer = context if context else REFUSAL_TEXT
    safe_answer = guard_output(raw_answer)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    record_prediction(
        endpoint="/support/ask",
        model_version=MODEL_VERSION,
        prediction={"refused": False, "sources": len(doc_ids)},
        confidence=float(sim),
        latency_ms=latency_ms,
    )
    return {
        "answer": safe_answer,
        "refused": False,
        "sources": doc_ids,
        "guardrails": {"level1": l1, "level2": l2, "combined": comb,
                       "similarity": round(sim, 4), "threshold": threshold,
                       "output_guard": True},
    }