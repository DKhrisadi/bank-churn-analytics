"""FastAPI service exposing live churn risk scoring, Hybrid RAG search, and grounded Retention Copilot."""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from churnguard.ai.copilot import RetentionCopilot
from churnguard.ai.rag_index import HybridPolicyRetriever
from churnguard.config import PATHS, load_config
from churnguard.modeling.embeddings import FRICTION_PROTOTYPES, get_torch_device

app = FastAPI(
    title="ChurnGuard Lab v2 — Indonesian Banking Retention Intelligence API",
    version="2.0.0",
    description="Real-time multimodal churn scoring (CatBoost + E5-Small), Hybrid RAG (LanceDB + BM25 + Cross-Encoder), and Guardrailed Retention Copilot.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    bank_id: str = Field(..., examples=["livin_mandiri"])
    platform: str = Field(default="android_play_store")
    app_version_minor: str = Field(default="unknown")
    content: str = Field(..., min_length=5)


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=3)
    bank_id: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)
    mode: str = Field(default="hybrid_rrf_rerank")


class _RuntimeState:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.banks = {b["bank_id"]: b for b in self.cfg["banks"]}
        self.cb_model: CatBoostClassifier | None = None
        self.bundle: dict[str, Any] | None = None
        self.embedder: SentenceTransformer | None = None
        self.proto_vecs: dict[str, np.ndarray] = {}
        self.retriever: HybridPolicyRetriever | None = None
        self.copilot: RetentionCopilot | None = None

    def ensure_predictor(self) -> None:
        if self.cb_model is not None:
            return
        model_path = PATHS.models_dir / "catboost_multimodal.cbm"
        bundle_path = PATHS.models_dir / "serving_bundle.pkl"
        if not model_path.exists() or not bundle_path.exists():
            raise HTTPException(status_code=503, detail="Trained model artifacts not found. Run modeling pipeline first.")
        self.cb_model = CatBoostClassifier()
        self.cb_model.load_model(str(model_path))
        with bundle_path.open("rb") as f:
            self.bundle = pickle.load(f)
        self.embedder = SentenceTransformer("intfloat/multilingual-e5-small", device=get_torch_device())
        for k, txt in FRICTION_PROTOTYPES.items():
            self.proto_vecs[k] = self.embedder.encode([txt], normalize_embeddings=True, convert_to_numpy=True)[0]

    def ensure_ai(self) -> None:
        if self.retriever is None:
            self.retriever = HybridPolicyRetriever(load_reranker=True)
        if self.copilot is None:
            self.copilot = RetentionCopilot(retriever=self.retriever)


STATE = _RuntimeState()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "2.0.0",
        "models_ready": (PATHS.models_dir / "catboost_multimodal.cbm").exists(),
        "lancedb_ready": (PATHS.lancedb_dir / "chunks_corpus.json").exists(),
        "reports_ready": (PATHS.reports_dir / "experiment_benchmark.json").exists(),
    }


@app.get("/api/v1/benchmark")
def get_benchmark() -> dict[str, Any]:
    exp_p = PATHS.reports_dir / "experiment_benchmark.json"
    ai_p = PATHS.reports_dir / "ai_eval_report.json"
    if not exp_p.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet.")
    payload = json.loads(exp_p.read_text(encoding="utf-8"))
    if ai_p.exists():
        payload["ai_eval"] = json.loads(ai_p.read_text(encoding="utf-8"))
    return payload


@app.post("/api/v1/predict")
def predict_churn_risk(req: PredictRequest) -> dict[str, Any]:
    if req.bank_id not in STATE.banks:
        raise HTTPException(status_code=400, detail=f"Unknown bank_id: {req.bank_id}")
    STATE.ensure_predictor()
    bank = STATE.banks[req.bank_id]
    text = req.content.strip()

    emb = STATE.embedder.encode([f"query: {text[:512]}"], normalize_embeddings=True, convert_to_numpy=True)[0]
    svd_feats = STATE.bundle["svd"].transform(emb.reshape(1, -1))[0]
    proto_scores = {k: float(emb @ v) for k, v in STATE.proto_vecs.items()}
    dominant_friction = max(proto_scores.items(), key=lambda kv: kv[1])[0]

    letters = [c for c in text if c.isalpha()]
    row: dict[str, Any] = {
        "is_digital_bank": 1 if bank["segment"] == "digital_bank" else 0,
        "is_ios": 1 if req.platform == "ios_app_store" else 0,
        "content_char_len": len(text),
        "content_word_count": len(text.split()),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "uppercase_ratio": sum(1 for c in letters if c.isupper()) / max(len(letters), 1),
        "review_hour_utc": 12,
        "review_dow": 3,
        "is_weekend": 0,
        "has_version_info": 0 if req.app_version_minor == "unknown" else 1,
        "bank_prior_review_count": 1000,
        "bank_rolling_7d_reviews": 250,
        "bank_rolling_30d_reviews": 1000,
        "bank_volume_surge_ratio": 1.0,
        "bank_rolling_7d_detractor_rate": 0.35,
        "bank_rolling_30d_detractor_rate": 0.35,
        "bank_detractor_momentum": 0.0,
        "bank_rolling_30d_avg_rating": 3.8,
        "bank_rolling_30d_cs_reply_rate": 0.5,
        "bank_rolling_30d_avg_reply_hours": 12.0,
        "version_prior_reviews": 100,
        "version_prior_detractor_rate": 0.35,
        "version_regression_delta": 0.0,
        "platform_rolling_30d_detractor_rate": 0.35,
        "log_store_reviews": 11.5,
        "bank_id": req.bank_id,
        "segment": bank["segment"],
        "platform": req.platform,
        "app_version_minor": req.app_version_minor,
    }
    row.update(proto_scores)
    for j, val in enumerate(svd_feats):
        row[f"e5_svd_{j:02d}"] = float(val)

    x_df = pd.DataFrame([row])[STATE.bundle["feature_columns"]]
    raw_p = float(STATE.cb_model.predict_proba(x_df)[:, 1][0])
    cal_p = float(STATE.bundle["calibrator"].transform([raw_p])[0])
    thr = float(STATE.bundle["optimal_threshold"])

    return {
        "bank_id": req.bank_id,
        "display_name": bank["display_name"],
        "raw_probability": round(raw_p, 4),
        "calibrated_churn_probability": round(cal_p, 4),
        "recommended_intervention": cal_p >= thr,
        "optimal_profit_threshold": thr,
        "dominant_friction": dominant_friction,
        "friction_similarities": {k: round(v, 4) for k, v in proto_scores.items()},
    }


@app.post("/api/v1/rag/search")
def rag_search(req: RagSearchRequest) -> dict[str, Any]:
    STATE.ensure_ai()
    chunks = STATE.retriever.search(req.query, bank_id=req.bank_id, top_k=req.top_k, mode=req.mode)
    return {"query": req.query, "mode": req.mode, "results": [c.model_dump() for c in chunks]}


@app.post("/api/v1/retention-plan")
def retention_plan(req: PredictRequest) -> dict[str, Any]:
    pred = predict_churn_risk(req)
    STATE.ensure_ai()
    case = {
        "review_id": "live_api_request",
        "bank_id": req.bank_id,
        "display_name": pred["display_name"],
        "churn_prob": pred["calibrated_churn_probability"],
        "dominant_friction": pred["dominant_friction"],
        "content": req.content,
        "top_shap_drivers": [
            {"feature": pred["dominant_friction"], "shap_value": 0.95, "feature_value": pred["friction_similarities"][pred["dominant_friction"]]}
        ],
    }
    plan, chunks = STATE.copilot.generate_grounded_plan(case, top_k=4)
    return {
        "prediction": pred,
        "retention_plan": plan.model_dump(),
        "retrieved_evidence": [c.model_dump() for c in chunks[:3]],
    }
