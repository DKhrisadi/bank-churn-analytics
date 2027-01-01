"""Strict anti-leakage feature registry, per-bank chronological splits, and LOBO cross-bank splits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import polars as pl

TARGET_COL = "is_churn_risk"
TEXT_COL = "content"

NUMERIC_FEATURES: list[str] = [
    "is_digital_bank",
    "is_ios",
    "content_char_len",
    "content_word_count",
    "exclamation_count",
    "question_count",
    "uppercase_ratio",
    "review_hour_utc",
    "review_dow",
    "is_weekend",
    "has_version_info",
    "bank_prior_review_count",
    "bank_rolling_7d_reviews",
    "bank_rolling_30d_reviews",
    "bank_volume_surge_ratio",
    "bank_rolling_7d_detractor_rate",
    "bank_rolling_30d_detractor_rate",
    "bank_detractor_momentum",
    "bank_rolling_30d_avg_rating",
    "bank_rolling_30d_cs_reply_rate",
    "bank_rolling_30d_avg_reply_hours",
    "version_prior_reviews",
    "version_prior_detractor_rate",
    "version_regression_delta",
    "platform_rolling_30d_detractor_rate",
    "log_store_reviews",
]

CATEGORICAL_FEATURES: list[str] = [
    "bank_id",
    "segment",
    "platform",
    "app_version_minor",
]

# Columns strictly forbidden as ML features (target, post-review outcomes, PII, audit flags)
FORBIDDEN_LEAKAGE_COLUMNS: set[str] = {
    "score",
    "is_churn_risk",
    "is_critical_churn",
    "audit_thumbs_up_count",
    "audit_has_cs_reply",
    "audit_cs_reply_latency_hours",
    "audit_explicit_exit_intent_flag",
    "thumbs_up_count",
    "has_cs_reply",
    "cs_reply_latency_hours",
    "explicit_exit_intent_flag",
    "reply_content",
    "replied_at",
    "user_name_raw",
    "reviewer_hash",
    "review_id",
}


def assert_no_leakage(feature_names: Iterable[str]) -> None:
    """Fail immediately if any forbidden post-outcome, target, or PII column enters features."""
    bad = sorted(set(feature_names) & FORBIDDEN_LEAKAGE_COLUMNS)
    if bad:
        raise ValueError(f"LEAKAGE DETECTED! Forbidden columns in feature set: {bad}")


@dataclass(frozen=True)
class SplitIndices:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    split_metadata: dict


def per_bank_chronological_split(
    df: pl.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> SplitIndices:
    """
    Strictly causal per-bank chronological split (Train 70% -> Val 15% -> Test 15%).
    Stratifying chronological cutoffs per bank prevents volume-velocity confounding
    (where high-velocity apps dominate the newest global window) while enforcing
    max(train.reviewed_at) <= min(val.reviewed_at) <= max(val.reviewed_at) <= min(test.reviewed_at)
    for EVERY bank individually.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("Invalid split fractions.")

    indexed = df.with_row_index("_row_idx")
    train_parts: list[int] = []
    val_parts: list[int] = []
    test_parts: list[int] = []
    bank_bounds: dict[str, dict] = {}

    for bank_id in sorted(indexed["bank_id"].unique().to_list()):
        sub = indexed.filter(pl.col("bank_id") == bank_id).sort(["reviewed_at", "review_id"])
        n = sub.height
        n_train = int(n * train_frac)
        n_val = int(n * (train_frac + val_frac))

        idx_arr = sub["_row_idx"].to_list()
        ts_arr = sub["reviewed_at"].to_list()

        tr = idx_arr[:n_train]
        va = idx_arr[n_train:n_val]
        te = idx_arr[n_val:]

        # Hard anti-leakage assertion per bank
        assert ts_arr[n_train - 1] <= ts_arr[n_train], f"Temporal overlap Train/Val for {bank_id}"
        assert ts_arr[n_val - 1] <= ts_arr[n_val], f"Temporal overlap Val/Test for {bank_id}"

        train_parts.extend(tr)
        val_parts.extend(va)
        test_parts.extend(te)
        bank_bounds[bank_id] = {
            "total": n,
            "train": len(tr),
            "val": len(va),
            "test": len(te),
            "train_end_utc": str(ts_arr[n_train - 1]),
            "val_start_utc": str(ts_arr[n_train]),
            "test_start_utc": str(ts_arr[n_val]),
            "test_end_utc": str(ts_arr[-1]),
        }

    return SplitIndices(
        train_idx=np.array(sorted(train_parts), dtype=np.int64),
        val_idx=np.array(sorted(val_parts), dtype=np.int64),
        test_idx=np.array(sorted(test_parts), dtype=np.int64),
        split_metadata={
            "strategy": "per_bank_strict_chronological",
            "train_frac": train_frac,
            "val_frac": val_frac,
            "test_frac": round(1.0 - train_frac - val_frac, 4),
            "n_train": len(train_parts),
            "n_val": len(val_parts),
            "n_test": len(test_parts),
            "per_bank_boundaries": bank_bounds,
        },
    )


def lobo_split(df: pl.DataFrame, holdout_bank: str, val_frac: float = 0.15) -> SplitIndices:
    """Leave-One-Bank-Out split: test on an unseen bank; train/val chronologically on the other 7."""
    indexed = df.with_row_index("_row_idx")
    test_df = indexed.filter(pl.col("bank_id") == holdout_bank)
    in_domain = indexed.filter(pl.col("bank_id") != holdout_bank)

    train_parts: list[int] = []
    val_parts: list[int] = []
    for bank_id in sorted(in_domain["bank_id"].unique().to_list()):
        sub = in_domain.filter(pl.col("bank_id") == bank_id).sort(["reviewed_at", "review_id"])
        n = sub.height
        cut = int(n * (1.0 - val_frac))
        idx_arr = sub["_row_idx"].to_list()
        train_parts.extend(idx_arr[:cut])
        val_parts.extend(idx_arr[cut:])

    test_parts = test_df["_row_idx"].to_list()
    return SplitIndices(
        train_idx=np.array(sorted(train_parts), dtype=np.int64),
        val_idx=np.array(sorted(val_parts), dtype=np.int64),
        test_idx=np.array(sorted(test_parts), dtype=np.int64),
        split_metadata={
            "strategy": "leave_one_bank_out",
            "holdout_bank": holdout_bank,
            "n_train": len(train_parts),
            "n_val": len(val_parts),
            "n_test": len(test_parts),
        },
    )
