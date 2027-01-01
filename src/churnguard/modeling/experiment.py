"""Full lab-grade ML experiment runner: MLflow tracking, 3-model arena, ablation, LOBO, SHAP, & drift."""

from __future__ import annotations

import json
import pickle
from datetime import UTC, datetime
from typing import Any

import duckdb
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from rich.console import Console
from rich.table import Table
from sklearn.metrics import average_precision_score

from churnguard.config import PATHS, load_config
from churnguard.modeling.embeddings import (
    FRICTION_PROTOTYPES,
    encode_reviews_e5,
    fit_transform_svd_train_only,
)
from churnguard.modeling.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    TEXT_COL,
    assert_no_leakage,
    lobo_split,
    per_bank_chronological_split,
)
from churnguard.modeling.metrics import (
    compute_drift_report,
    delong_paired_test,
    evaluate_predictions,
    fit_isotonic_calibrator,
    optimize_profit_threshold,
    paired_bootstrap_ci,
    retention_net_profit_idr,
)
from churnguard.modeling.models import (
    ModelResult,
    train_catboost_model,
    train_indobert_finetuned,
    train_multimodal_fusion,
    train_tabm_deep_tabular,
    train_tfidf_logreg,
)

console = Console()


def _build_feature_frames(
    df: pl.DataFrame,
    svd_tr: np.ndarray,
    svd_va: np.ndarray,
    svd_te: np.ndarray,
    proto_sims: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Assemble strict leakage-free multimodal DataFrames (tabular + E5 SVD + friction prototypes)."""
    assert_no_leakage(NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    proto_cols = list(FRICTION_PROTOTYPES.keys())
    svd_cols = [f"e5_svd_{i:02d}" for i in range(svd_tr.shape[1])]
    all_num_cols = NUMERIC_FEATURES + proto_cols + svd_cols

    def _slice(idx: np.ndarray, svd_mat: np.ndarray) -> pd.DataFrame:
        sub = df[idx].select(NUMERIC_FEATURES + CATEGORICAL_FEATURES).to_pandas()
        for col in CATEGORICAL_FEATURES:
            sub[col] = sub[col].fillna("unknown").astype(str)
        for col in NUMERIC_FEATURES:
            sub[col] = pd.to_numeric(sub[col], errors="coerce").fillna(0.0).astype(np.float32)
        for pcol in proto_cols:
            sub[pcol] = proto_sims[pcol][idx].astype(np.float32)
        for j, scol in enumerate(svd_cols):
            sub[scol] = svd_mat[:, j].astype(np.float32)
        return sub

    return _slice(train_idx, svd_tr), _slice(val_idx, svd_va), _slice(test_idx, svd_te), all_num_cols


def run_modeling_experiment() -> dict[str, Any]:
    PATHS.ensure_dirs()
    cfg = load_config()
    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    econ = exp_cfg["economics"]
    clv = float(econ["avg_annual_clv_idr"])
    cost = float(econ["intervention_cost_idr"])
    save_rate = float(econ["expected_save_rate"])

    # Load Gold point-in-time feature mart
    gold_path = PATHS.gold / "mart_pit_churn_features.parquet"
    df = pl.read_parquet(gold_path).sort(["reviewed_at", "review_id"])
    console.print(f"[bold]Loaded Gold PIT feature mart:[/bold] {df.height:,} rows across {df['bank_id'].n_unique()} banks")

    # 1. Strict per-bank chronological split
    split = per_bank_chronological_split(
        df,
        train_frac=float(exp_cfg["temporal_split"]["train_frac"]),
        val_frac=float(exp_cfg["temporal_split"]["val_frac"]),
    )
    y_all = df[TARGET_COL].to_numpy().astype(np.int64)
    y_tr, y_va, y_te = y_all[split.train_idx], y_all[split.val_idx], y_all[split.test_idx]

    texts_all = df[TEXT_COL].to_list()
    texts_tr = [texts_all[i] for i in split.train_idx]
    texts_va = [texts_all[i] for i in split.val_idx]
    texts_te = [texts_all[i] for i in split.test_idx]

    # 2. Multilingual E5-small embeddings + strictly Train-fit TruncatedSVD
    embeddings, proto_sims = encode_reviews_e5(df["review_id"].to_list(), texts_all)
    svd_model, svd_tr, svd_va, svd_te = fit_transform_svd_train_only(
        embeddings, split.train_idx, split.val_idx, split.test_idx, n_components=32, seed=seed
    )

    x_tr, x_va, x_te, all_num_cols = _build_feature_frames(
        df, svd_tr, svd_va, svd_te, proto_sims, split.train_idx, split.val_idx, split.test_idx
    )

    # Configure local MLflow tracking
    mlflow.set_tracking_uri(f"sqlite:///{PATHS.root / 'mlflow.db'}")
    mlflow.set_experiment(exp_cfg["name"])

    results: dict[str, ModelResult] = {}

    # ── Arm 0: TF-IDF + Logistic Regression Baseline ─────────────────────────
    console.print("[bold cyan]Training Arm 0: TF-IDF + LogisticRegression (Linear Text Baseline)...[/bold cyan]")
    results["tfidf_logreg_baseline"] = train_tfidf_logreg(texts_tr, y_tr, texts_va, texts_te, seed=seed)

    # ── Ablation Arm: CatBoost Tabular-Only (No Text / No Embeddings) ────────
    console.print("[bold cyan]Training Ablation Arm: CatBoost Tabular-Only (Operational Features Only)...[/bold cyan]")
    tab_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    cb_tab_res, _ = train_catboost_model(
        x_tr[tab_cols], y_tr, x_va[tab_cols], y_va, x_te[tab_cols],
        cat_cols=CATEGORICAL_FEATURES,
        model_name="catboost_tabular_only",
        family="Operational Tabular Ablation",
        n_trials=5,
        seed=seed,
        compute_shap=False,
    )
    results["catboost_tabular_only"] = cb_tab_res

    # ── Model 1: CatBoost Multimodal GBDT (+ SHAP) ───────────────────────────
    console.print("[bold cyan]Training Model 1: CatBoost Multimodal (Tabular + E5 Embeddings + Prototypes)...[/bold cyan]")
    cb_res, shap_bundle = train_catboost_model(
        x_tr, y_tr, x_va, y_va, x_te,
        cat_cols=CATEGORICAL_FEATURES,
        model_name="catboost_multimodal",
        family="Multimodal GBDT",
        n_trials=8,
        seed=seed,
        compute_shap=True,
    )
    results["catboost_multimodal"] = cb_res

    # ── Model 2: TabM (ICLR 2025) Deep Tabular Ensemble on MPS ───────────────
    console.print("[bold cyan]Training Model 2: TabM (ICLR 2025 Deep Tabular Ensemble, PyTorch MPS)...[/bold cyan]")
    results["tabm_deep_tabular"] = train_tabm_deep_tabular(
        x_tr[all_num_cols].to_numpy(), x_tr[CATEGORICAL_FEATURES], y_tr,
        x_va[all_num_cols].to_numpy(), x_va[CATEGORICAL_FEATURES], y_va,
        x_te[all_num_cols].to_numpy(), x_te[CATEGORICAL_FEATURES],
        seed=seed,
    )

    # ── Model 3A: Fine-Tuned IndoBERT on Apple Silicon MPS ───────────────────
    console.print("[bold cyan]Training Model 3A: Fine-Tuned IndoBERT (Indonesian Transformer, PyTorch MPS)...[/bold cyan]")
    results["indobert_finetuned"] = train_indobert_finetuned(
        texts_tr, y_tr, texts_va, y_va, texts_te, seed=seed, epochs=2, batch_size=64, max_length=128
    )

    # ── Model 3B: Multimodal Calibrated Stacking Fusion ──────────────────────
    console.print("[bold cyan]Training Model 3B: Multimodal Stacking Fusion (CatBoost + TabM + IndoBERT + Ops)...[/bold cyan]")
    ops_cols = ["bank_rolling_7d_detractor_rate", "version_regression_delta", "is_ios", "is_digital_bank"]
    results["multimodal_fusion_stack"] = train_multimodal_fusion(
        val_preds={k: results[k].val_probs_raw for k in ["catboost_multimodal", "tabm_deep_tabular", "indobert_finetuned"]},
        y_val=y_va,
        test_preds={k: results[k].test_probs_raw for k in ["catboost_multimodal", "tabm_deep_tabular", "indobert_finetuned"]},
        val_ops=x_va[ops_cols].to_numpy(),
        test_ops=x_te[ops_cols].to_numpy(),
        seed=seed,
    )

    # ── Validation-Only Calibration, Thresholding, Metrics, & MLflow Logging ─
    calibrated_test_probs: dict[str, np.ndarray] = {}
    calibrated_val_probs: dict[str, np.ndarray] = {}
    model_reports: dict[str, dict[str, Any]] = {}
    calibrators: dict[str, Any] = {}

    for name, res in results.items():
        cal = fit_isotonic_calibrator(y_va, res.val_probs_raw)
        calibrators[name] = cal
        p_va_cal = cal.transform(np.clip(res.val_probs_raw, 1e-6, 1.0 - 1e-6))
        p_te_cal = cal.transform(np.clip(res.test_probs_raw, 1e-6, 1.0 - 1e-6))
        calibrated_val_probs[name] = p_va_cal
        calibrated_test_probs[name] = p_te_cal

        opt_thr, _ = optimize_profit_threshold(y_va, p_va_cal, clv, cost, save_rate)
        ev = evaluate_predictions(y_te, res.test_probs_raw, p_te_cal, opt_thr, clv, cost, save_rate)

        model_reports[name] = {
            "name": name,
            "family": res.family,
            "train_seconds": res.train_seconds,
            "infer_ms_per_sample_p95": res.infer_ms_per_sample_p95,
            "best_params": res.best_params,
            "test_metrics": ev,
        }

        with mlflow.start_run(run_name=name):
            mlflow.log_params({f"p_{k}": str(v)[:200] for k, v in res.best_params.items()})
            mlflow.log_metrics(
                {
                    "test_pr_auc": ev["pr_auc"],
                    "test_roc_auc": ev["roc_auc"],
                    "test_f1_macro": ev["f1_macro_at_05"],
                    "test_brier_cal": ev["brier_calibrated"],
                    "test_ece_cal": ev["ece_calibrated"],
                    "test_net_profit_idr": ev["economics_at_opt_threshold"]["net_profit_idr"],
                    "train_seconds": res.train_seconds,
                    "infer_ms_p95": res.infer_ms_per_sample_p95,
                }
            )

    # Naive policy baselines for ROI comparison
    always_target_econ = retention_net_profit_idr(y_te, np.ones_like(y_te), clv, cost, save_rate)
    never_target_econ = retention_net_profit_idr(y_te, np.zeros_like(y_te), clv, cost, save_rate)

    # ── Pairwise Statistical Significance Tests (DeLong + 1,000 Bootstrap) ───
    comparisons = [
        ("multimodal_fusion_stack", "tfidf_logreg_baseline"),
        ("catboost_multimodal", "tfidf_logreg_baseline"),
        ("tabm_deep_tabular", "tfidf_logreg_baseline"),
        ("indobert_finetuned", "tfidf_logreg_baseline"),
        ("catboost_multimodal", "catboost_tabular_only"),
        ("multimodal_fusion_stack", "catboost_multimodal"),
        ("multimodal_fusion_stack", "indobert_finetuned"),
        ("catboost_multimodal", "tabm_deep_tabular"),
        ("indobert_finetuned", "catboost_multimodal"),
    ]
    stat_tests = []
    for a, b in comparisons:
        dl = delong_paired_test(y_te, calibrated_test_probs[a], calibrated_test_probs[b])
        bs = paired_bootstrap_ci(y_te, calibrated_test_probs[a], calibrated_test_probs[b], n_boot=1000, seed=seed)
        stat_tests.append({"model_a": a, "model_b": b, "delong_auroc": dl, "bootstrap_pr_auc": bs})

    # ── Per-Bank Breakdown for Top Model (Multimodal Fusion & CatBoost) ──────
    test_banks = df[split.test_idx]["bank_id"].to_list()
    per_bank_perf = []
    for bank_id in sorted(set(test_banks)):
        mask = np.array([b == bank_id for b in test_banks])
        yb = y_te[mask]
        row = {"bank_id": bank_id, "n_test": int(mask.sum()), "detractor_rate": round(float(yb.mean()), 4)}
        for mkey in ["tfidf_logreg_baseline", "catboost_multimodal", "tabm_deep_tabular", "indobert_finetuned", "multimodal_fusion_stack"]:
            pb = calibrated_test_probs[mkey][mask]
            row[f"{mkey}_pr_auc"] = round(float(average_precision_score(yb, pb)), 4) if yb.min() != yb.max() else 0.0
        per_bank_perf.append(row)

    # ── Leave-One-Bank-Out (LOBO) Cross-Bank Generalization Test ─────────────
    lobo_results = []
    for holdout_bank in exp_cfg["lobo_holdout_banks"]:
        console.print(f"[bold magenta]Running Leave-One-Bank-Out (LOBO) holdout={holdout_bank}...[/bold magenta]")
        ls = lobo_split(df, holdout_bank)
        ly_tr, ly_va, ly_te = y_all[ls.train_idx], y_all[ls.val_idx], y_all[ls.test_idx]
        _, lsvd_tr, lsvd_va, lsvd_te = fit_transform_svd_train_only(
            embeddings, ls.train_idx, ls.val_idx, ls.test_idx, n_components=32, seed=seed
        )
        lx_tr, lx_va, lx_te, lnum_cols = _build_feature_frames(
            df, lsvd_tr, lsvd_va, lsvd_te, proto_sims, ls.train_idx, ls.val_idx, ls.test_idx
        )
        # Drop bank_id & app_version_minor in LOBO so test bank is truly zero-shot!
        lobo_cats = ["segment", "platform"]
        lobo_cols = lnum_cols + lobo_cats
        l_texts_tr = [texts_all[i] for i in ls.train_idx]
        l_texts_va = [texts_all[i] for i in ls.val_idx]
        l_texts_te = [texts_all[i] for i in ls.test_idx]

        l_lr = train_tfidf_logreg(l_texts_tr, ly_tr, l_texts_va, l_texts_te, seed=seed)
        l_cb, _ = train_catboost_model(
            lx_tr[lobo_cols], ly_tr, lx_va[lobo_cols], ly_va, lx_te[lobo_cols],
            cat_cols=lobo_cats, model_name=f"lobo_catboost_{holdout_bank}",
            n_trials=4, seed=seed, compute_shap=False,
        )
        l_tabm = train_tabm_deep_tabular(
            lx_tr[lnum_cols].to_numpy(), lx_tr[lobo_cats], ly_tr,
            lx_va[lnum_cols].to_numpy(), lx_va[lobo_cats], ly_va,
            lx_te[lnum_cols].to_numpy(), lx_te[lobo_cats],
            seed=seed, epochs=20,
        )

        lobo_entry = {
            "holdout_bank": holdout_bank,
            "n_test": int(len(ly_te)),
            "detractor_rate": round(float(ly_te.mean()), 4),
            "models": {},
        }
        for key, mres in [("tfidf_logreg_baseline", l_lr), ("catboost_multimodal", l_cb), ("tabm_deep_tabular", l_tabm)]:
            cal = fit_isotonic_calibrator(ly_va, mres.val_probs_raw)
            p_cal = cal.transform(np.clip(mres.test_probs_raw, 1e-6, 1.0 - 1e-6))
            thr, _ = optimize_profit_threshold(ly_va, cal.transform(np.clip(mres.val_probs_raw, 1e-6, 1.0 - 1e-6)), clv, cost, save_rate)
            ev = evaluate_predictions(ly_te, mres.test_probs_raw, p_cal, thr, clv, cost, save_rate)
            lobo_entry["models"][key] = {
                "pr_auc": ev["pr_auc"],
                "roc_auc": ev["roc_auc"],
                "brier_calibrated": ev["brier_calibrated"],
                "ece_calibrated": ev["ece_calibrated"],
            }
        lobo_results.append(lobo_entry)

    # ── Temporal Drift Report (Train vs Out-of-Time Test) ────────────────────
    drift_features = [
        "bank_rolling_7d_detractor_rate",
        "bank_rolling_30d_detractor_rate",
        "bank_volume_surge_ratio",
        "version_regression_delta",
        "content_char_len",
        "sem_outage_login",
        "sem_fee_admin",
        "sem_payment_qris_transfer",
        "sem_cs_support_failure",
        "sem_kyc_account_block",
        "sem_exit_switching",
    ]
    tr_drift_dict = {c: x_tr[c].to_numpy() for c in drift_features}
    te_drift_dict = {c: x_te[c].to_numpy() for c in drift_features}
    cb_train_cal = calibrators["catboost_multimodal"].transform(np.clip(cb_res.train_probs_raw, 1e-6, 1.0 - 1e-6))
    drift_report = compute_drift_report(
        tr_drift_dict, te_drift_dict, cb_train_cal, calibrated_test_probs["catboost_multimodal"]
    )

    # ── Export Top High-Risk Real Test Cases with Exact Per-Customer SHAP ────
    test_meta_df = df[split.test_idx].select(
        [
            "review_id", "bank_id", "display_name", "segment", "platform",
            "app_version", "reviewed_at", "score", "is_churn_risk",
            "content", "audit_explicit_exit_intent_flag",
            "bank_rolling_7d_detractor_rate", "version_regression_delta",
        ]
    ).to_dicts()

    fusion_te = calibrated_test_probs["multimodal_fusion_stack"]
    cb_te = calibrated_test_probs["catboost_multimodal"]
    tabm_te = calibrated_test_probs["tabm_deep_tabular"]
    bert_te = calibrated_test_probs["indobert_finetuned"]
    shap_mat = shap_bundle["test_shap_matrix"]
    feat_names = shap_bundle["feature_names"]

    # Pick diverse real high-risk cases across all 8 banks (3-4 per bank)
    high_risk_cases = []
    for bank_id in sorted({r["bank_id"] for r in test_meta_df}):
        bank_indices = [
            i for i, r in enumerate(test_meta_df)
            if r["bank_id"] == bank_id and len(r["content"]) >= 45 and fusion_te[i] >= 0.65
        ]
        bank_indices.sort(key=lambda i: (test_meta_df[i]["audit_explicit_exit_intent_flag"], fusion_te[i]), reverse=True)
        for idx in bank_indices[:4]:
            r = test_meta_df[idx]
            sv = shap_mat[idx]
            top_idx = np.argsort(-np.abs(sv))[:6]
            drivers = [
                {
                    "feature": feat_names[j],
                    "shap_value": round(float(sv[j]), 4),
                    "feature_value": (
                        round(float(x_te.iloc[idx, j]), 4)
                        if not isinstance(x_te.iloc[idx, j], str)
                        else str(x_te.iloc[idx, j])
                    ),
                }
                for j in top_idx
            ]
            # Identify dominant semantic friction driver
            proto_scores = {k: round(float(x_te.iloc[idx][k]), 4) for k in FRICTION_PROTOTYPES}
            top_friction = max(proto_scores.items(), key=lambda kv: kv[1])[0]
            high_risk_cases.append(
                {
                    "review_id": r["review_id"],
                    "bank_id": r["bank_id"],
                    "display_name": r["display_name"],
                    "segment": r["segment"],
                    "platform": r["platform"],
                    "app_version": r["app_version"],
                    "reviewed_at": str(r["reviewed_at"]),
                    "observed_score": int(r["score"]),
                    "observed_churn_risk": int(r["is_churn_risk"]),
                    "explicit_exit_intent": bool(r["audit_explicit_exit_intent_flag"]),
                    "content": r["content"][:600],
                    "probabilities": {
                        "multimodal_fusion_stack": round(float(fusion_te[idx]), 4),
                        "catboost_multimodal": round(float(cb_te[idx]), 4),
                        "tabm_deep_tabular": round(float(tabm_te[idx]), 4),
                        "indobert_finetuned": round(float(bert_te[idx]), 4),
                    },
                    "dominant_friction": top_friction,
                    "friction_similarities": proto_scores,
                    "top_shap_drivers": drivers,
                }
            )

    # Persist production serving bundle (CatBoost + Calibrator + SVD + metadata) for FastAPI live /predict
    cb_res.artifact.save_model(str(PATHS.models_dir / "catboost_multimodal.cbm"))
    with (PATHS.models_dir / "serving_bundle.pkl").open("wb") as f:
        pickle.dump(
            {
                "svd": svd_model,
                "calibrator": calibrators["catboost_multimodal"],
                "optimal_threshold": model_reports["catboost_multimodal"]["test_metrics"]["optimal_profit_threshold"],
                "feature_columns": list(x_tr.columns),
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
            },
            f,
        )

    # Also pull Switching Flows & Release Regression from DuckDB Gold for complete report bundle
    con = duckdb.connect(str(PATHS.duckdb_path), read_only=True)
    switching_rows = con.execute(
        """
        SELECT source_bank_id, target_bank_id, switching_mention_count,
               explicit_exit_mentions, round(avg_source_score, 2) AS avg_source_score
        FROM analytics.mart_bank_switching_flows
        ORDER BY switching_mention_count DESC
        LIMIT 30
        """
    ).fetchdf().to_dict(orient="records")

    release_rows = con.execute(
        """
        SELECT bank_id, display_name, segment, platform, app_version_minor,
               review_count, round(detractor_rate, 4) AS detractor_rate,
               round(critical_1star_rate, 4) AS critical_1star_rate,
               round(avg_rating, 2) AS avg_rating
        FROM analytics.mart_release_regression
        ORDER BY detractor_rate DESC, review_count DESC
        LIMIT 24
        """
    ).fetchdf().to_dict(orient="records")

    bank_summary_rows = con.execute(
        """
        SELECT
            bank_id,
            max(display_name) AS display_name,
            max(segment) AS segment,
            count(*) AS total_reviews,
            sum(case when platform = 'android_play_store' then 1 else 0 end) AS android_reviews,
            sum(case when platform = 'ios_app_store' then 1 else 0 end) AS ios_reviews,
            round(avg(score::double), 2) AS avg_score,
            round(avg(is_churn_risk::double), 4) AS detractor_rate,
            round(avg(is_critical_churn::double), 4) AS critical_1star_rate,
            sum(audit_explicit_exit_intent_flag) AS explicit_exit_count,
            round(avg(audit_has_cs_reply::double), 4) AS cs_reply_rate,
            round(median(audit_cs_reply_latency_hours), 2) AS median_reply_hours
        FROM analytics.mart_pit_churn_features
        GROUP BY bank_id
        ORDER BY detractor_rate DESC
        """
    ).fetchdf().to_dict(orient="records")
    con.close()

    # Print leaderboard summary table
    tbl = Table(title="ChurnGuard Lab v2 — Strict Chronological Out-of-Time Benchmark")
    tbl.add_column("Model", style="cyan")
    tbl.add_column("Family", style="magenta")
    tbl.add_column("PR-AUC", justify="right")
    tbl.add_column("ROC-AUC", justify="right")
    tbl.add_column("Brier (Cal)", justify="right")
    tbl.add_column("ECE (Cal)", justify="right")
    tbl.add_column("Net Profit (IDR)", justify="right")
    tbl.add_column("p95 ms", justify="right")
    for mname, mrep in sorted(model_reports.items(), key=lambda kv: kv[1]["test_metrics"]["pr_auc"], reverse=True):
        tm = mrep["test_metrics"]
        tbl.add_row(
            mname,
            mrep["family"],
            f"{tm['pr_auc']:.4f}",
            f"{tm['roc_auc']:.4f}",
            f"{tm['brier_calibrated']:.4f}",
            f"{tm['ece_calibrated']:.4f}",
            f"Rp {tm['economics_at_opt_threshold']['net_profit_idr']:,.0f}",
            f"{mrep['infer_ms_per_sample_p95']:.2f}",
        )
    console.print(tbl)

    full_report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "experiment_name": exp_cfg["name"],
        "seed": seed,
        "dataset_summary": {
            "total_rows": df.height,
            "n_banks": df["bank_id"].n_unique(),
            "overall_detractor_rate": round(float(y_all.mean()), 4),
            "train_detractor_rate": round(float(y_tr.mean()), 4),
            "val_detractor_rate": round(float(y_va.mean()), 4),
            "test_detractor_rate": round(float(y_te.mean()), 4),
            "split": split.split_metadata,
            "economics_assumptions": econ,
        },
        "bank_overview": bank_summary_rows,
        "models": model_reports,
        "naive_baselines": {
            "always_target": always_target_econ,
            "never_target": never_target_econ,
        },
        "statistical_significance": stat_tests,
        "per_bank_test_performance": per_bank_perf,
        "lobo_cross_bank_generalization": lobo_results,
        "shap_global_importance": shap_bundle["global_importance"],
        "temporal_drift_report": drift_report,
        "switching_flows": switching_rows,
        "release_regression": release_rows,
    }

    (PATHS.reports_dir / "experiment_benchmark.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (PATHS.reports_dir / "high_risk_cases.json").write_text(
        json.dumps(high_risk_cases, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    console.print(f"[green]Experiment benchmark saved -> {PATHS.reports_dir / 'experiment_benchmark.json'}[/green]")
    return full_report


if __name__ == "__main__":
    run_modeling_experiment()
