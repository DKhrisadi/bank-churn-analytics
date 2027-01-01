"""Strict Pydantic v2 schemas for Hybrid RAG retrieval, Guardrails, and Retention Copilot output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RootCauseCategory = Literal[
    "app_outage_login",
    "fee_admin_friction",
    "payment_qris_transfer",
    "cs_support_failure",
    "kyc_account_block",
    "competitor_switching",
    "general_experience",
]

RiskTier = Literal["CRITICAL", "HIGH", "MODERATE", "LOW"]


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    bank_id: str
    bank_name: str
    source_type: str
    source_url: str
    title: str
    text: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class GuardrailAudit(BaseModel):
    passed: bool
    prompt_injection_detected: bool = False
    hallucinated_contacts_blocked: bool = False
    unauthorized_compensation_blocked: bool = False
    citation_verified: bool = True
    violations: list[str] = Field(default_factory=list)


class RetentionActionPlan(BaseModel):
    review_id: str
    bank_id: str
    bank_name: str
    risk_tier: RiskTier
    calibrated_churn_probability: float = Field(ge=0.0, le=1.0)
    root_cause_category: RootCauseCategory
    executive_summary_id: str = Field(min_length=20)
    recommended_actions: list[str] = Field(min_length=2, max_length=5)
    official_escalation_channel: str = Field(min_length=5)
    rm_outreach_draft_id: str = Field(min_length=30)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    guardrail_audit: GuardrailAudit
    model_arm: str
    latency_ms: float
