"""FastAPI endpoint integration tests verifying live health, benchmark, scoring, and RAG search."""

from __future__ import annotations

from fastapi.testclient import TestClient

from churnguard.api.app import app
from churnguard.config import PATHS

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == "2.0.0"


def test_benchmark_endpoint() -> None:
    if not (PATHS.reports_dir / "experiment_benchmark.json").exists():
        return
    resp = client.get("/api/v1/benchmark")
    assert resp.status_code == 200
    body = resp.json()
    assert "models" in body
    assert "catboost_multimodal" in body["models"]
    assert "tabm_deep_tabular" in body["models"]
    assert "indobert_finetuned" in body["models"]


def test_predict_and_rag_endpoints_live() -> None:
    if not (PATHS.models_dir / "catboost_multimodal.cbm").exists():
        return
    resp = client.post(
        "/api/v1/predict",
        json={
            "bank_id": "livin_mandiri",
            "platform": "android_play_store",
            "app_version_minor": "3.0",
            "content": "Aplikasi error terus tidak bisa login saat butuh transfer darurat, mau pindah bank saja.",
        },
    )
    assert resp.status_code == 200
    pred = resp.json()
    assert 0.0 <= pred["calibrated_churn_probability"] <= 1.0
    assert pred["calibrated_churn_probability"] >= 0.50

    if not (PATHS.lancedb_dir / "chunks_corpus.json").exists():
        return
    rag = client.post(
        "/api/v1/rag/search",
        json={
            "query": "call center resmi kontak pengaduan Livin Mandiri",
            "bank_id": "livin_mandiri",
            "top_k": 3,
            "mode": "hybrid_rrf",
        },
    )
    assert rag.status_code == 200
    results = rag.json()["results"]
    assert len(results) == 3
    assert all(r["bank_id"] == "livin_mandiri" for r in results)
