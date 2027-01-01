"""Pandera Polars data contracts & PII pseudonymization (UU PDP compliant)."""

from __future__ import annotations

import hashlib
from typing import Any

import pandera.polars as pa
import polars as pl

from churnguard.config import get_pii_salt, load_config


def pseudonymize_reviewer(raw_name: str | None, bank_id: str) -> str:
    """Deterministic salted SHA-256 hash so zero raw PII enters Silver/Gold layers."""
    salt = get_pii_salt()
    payload = f"{salt}|{bank_id}|{(raw_name or 'anonymous').strip().lower()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_silver_review_schema(valid_bank_ids: list[str]) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        columns={
            "review_id": pa.Column(pl.String, unique=True, nullable=False),
            "bank_id": pa.Column(pl.String, checks=pa.Check.isin(valid_bank_ids), nullable=False),
            "platform": pa.Column(
                pl.String,
                checks=pa.Check.isin(["android_play_store", "ios_app_store"]),
                nullable=False,
            ),
            "reviewer_hash": pa.Column(
                pl.String,
                checks=pa.Check.str_matches(r"^[0-9a-f]{64}$"),
                nullable=False,
            ),
            "content": pa.Column(pl.String, nullable=False),
            "score": pa.Column(
                pl.Int64,
                checks=[pa.Check.greater_than_or_equal_to(1), pa.Check.less_than_or_equal_to(5)],
                nullable=False,
            ),
            "thumbs_up_count": pa.Column(
                pl.Int64, checks=pa.Check.greater_than_or_equal_to(0), nullable=False
            ),
            "reviewed_at": pa.Column(pl.Datetime("us", "UTC"), nullable=False),
        },
        strict=False,
    )


def validate_silver_reviews(df: pl.DataFrame) -> dict[str, Any]:
    """Validate Silver unified reviews against formal Pandera contract + PII zero-leak check."""
    cfg = load_config()
    valid_banks = [b["bank_id"] for b in cfg["banks"]]
    if "user_name_raw" in df.columns:
        raise AssertionError("PII violation: raw 'user_name_raw' column must not exist in Silver.")

    schema = build_silver_review_schema(valid_banks)
    validated = schema.validate(df, lazy=True)

    return {
        "contract_status": "PASSED",
        "rows_validated": validated.height,
        "unique_banks": validated["bank_id"].n_unique(),
        "platforms": validated["platform"].unique().to_list(),
        "min_reviewed_at": str(validated["reviewed_at"].min()),
        "max_reviewed_at": str(validated["reviewed_at"].max()),
        "pii_raw_columns_present": False,
    }
