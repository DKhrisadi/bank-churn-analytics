"""Lab-grade evaluation metrics: DeLong test, paired bootstrap CI, ECE, calibration, ROI & PSI drift."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not np.any(mask):
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def calibration_curve_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not np.any(mask):
            continue
        out.append(
            {
                "bin": i,
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "count": int(mask.sum()),
                "mean_pred": round(float(y_prob[mask].mean()), 4),
                "observed_rate": round(float(y_true[mask].mean()), 4),
            }
        )
    return out


def fit_isotonic_calibrator(y_val: np.ndarray, p_val: np.ndarray) -> IsotonicRegression:
    cal = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    cal.fit(np.clip(p_val, 1e-6, 1.0 - 1e-6), y_val)
    return cal


def retention_net_profit_idr(
    y_true: np.ndarray,
    y_pred_bin: np.ndarray,
    clv_idr: float = 1_850_000.0,
    intervention_cost_idr: float = 45_000.0,
    save_rate: float = 0.22,
) -> dict[str, float]:
    """Compute realistic Indonesian banking retention campaign net profit (IDR)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred_bin = np.asarray(y_pred_bin, dtype=np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred_bin == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred_bin == 1)))
    targeted = tp + fp
    saved_value = tp * clv_idr * save_rate
    total_cost = targeted * intervention_cost_idr
    net_profit = saved_value - total_cost
    roi_pct = (net_profit / total_cost * 100.0) if total_cost > 0 else 0.0
    return {
        "targeted_customers": targeted,
        "true_positives_reached": tp,
        "false_positives_wasted": fp,
        "gross_saved_clv_idr": round(float(saved_value), 2),
        "campaign_cost_idr": round(float(total_cost), 2),
        "net_profit_idr": round(float(net_profit), 2),
        "profit_per_customer_idr": round(float(net_profit / max(len(y_true), 1)), 2),
        "roi_pct": round(float(roi_pct), 2),
    }


def optimize_profit_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    clv_idr: float = 1_850_000.0,
    intervention_cost_idr: float = 45_000.0,
    save_rate: float = 0.22,
) -> tuple[float, float]:
    """Select decision threshold strictly on validation set maximizing Expected Net Retention Profit."""
    best_thr = 0.5
    best_profit = -1e18
    for thr in np.linspace(0.05, 0.90, 86):
        pred = (p_val >= thr).astype(np.int64)
        prof = retention_net_profit_idr(y_val, pred, clv_idr, intervention_cost_idr, save_rate)["net_profit_idr"]
        if prof > best_profit:
            best_profit = prof
            best_thr = float(thr)
    return round(best_thr, 4), float(best_profit)


def evaluate_predictions(
    y_true: np.ndarray,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    threshold: float,
    clv_idr: float = 1_850_000.0,
    intervention_cost_idr: float = 45_000.0,
    save_rate: float = 0.22,
) -> dict[str, Any]:
    p_raw = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_cal = np.clip(np.asarray(p_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_pred_default = (p_cal >= 0.5).astype(np.int64)
    y_pred_opt = (p_cal >= threshold).astype(np.int64)

    return {
        "pr_auc": round(float(average_precision_score(y_true, p_cal)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, p_cal)), 5),
        "pr_auc_raw": round(float(average_precision_score(y_true, p_raw)), 5),
        "roc_auc_raw": round(float(roc_auc_score(y_true, p_raw)), 5),
        "f1_macro_at_05": round(float(f1_score(y_true, y_pred_default, average="macro")), 5),
        "f1_pos_at_05": round(float(f1_score(y_true, y_pred_default)), 5),
        "precision_at_05": round(float(precision_score(y_true, y_pred_default, zero_division=0)), 5),
        "recall_at_05": round(float(recall_score(y_true, y_pred_default, zero_division=0)), 5),
        "log_loss_raw": round(float(log_loss(y_true, p_raw)), 5),
        "log_loss_calibrated": round(float(log_loss(y_true, p_cal)), 5),
        "brier_raw": round(float(brier_score_loss(y_true, p_raw)), 5),
        "brier_calibrated": round(float(brier_score_loss(y_true, p_cal)), 5),
        "ece_raw": round(expected_calibration_error(y_true, p_raw), 5),
        "ece_calibrated": round(expected_calibration_error(y_true, p_cal), 5),
        "optimal_profit_threshold": threshold,
        "economics_at_opt_threshold": retention_net_profit_idr(
            y_true, y_pred_opt, clv_idr, intervention_cost_idr, save_rate
        ),
        "economics_at_05": retention_net_profit_idr(
            y_true, y_pred_default, clv_idr, intervention_cost_idr, save_rate
        ),
        "calibration_bins": calibration_curve_bins(y_true, p_cal),
    }


# ── Exact Fast DeLong's Test (Sun & Xu, 2014) ────────────────────────────────

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = midranks
    return out


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_paired_test(y_true: np.ndarray, p_model_a: np.ndarray, p_model_b: np.ndarray) -> dict[str, float]:
    """Exact two-sided paired DeLong test for AUROC(model_a) - AUROC(model_b)."""
    y = np.asarray(y_true, dtype=np.int64)
    order = np.argsort(-y)
    m = int(np.sum(y == 1))
    preds = np.vstack([np.asarray(p_model_a)[order], np.asarray(p_model_b)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-12:
        return {"auc_a": round(float(aucs[0]), 5), "auc_b": round(float(aucs[1]), 5), "delta_auc": round(diff, 5), "z_stat": 0.0, "p_value": 1.0}
    z = diff / np.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 5),
        "auc_b": round(float(aucs[1]), 5),
        "delta_auc": round(diff, 5),
        "z_stat": round(float(z), 4),
        "p_value": round(p, 6),
    }


def paired_bootstrap_ci(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% confidence intervals for delta PR-AUC, delta Brier, and standalone PR-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(p_a, dtype=np.float64)
    pb = np.asarray(p_b, dtype=np.float64)

    pr_diffs = np.empty(n_boot, dtype=np.float64)
    brier_diffs = np.empty(n_boot, dtype=np.float64)
    pr_a_vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        if yi.min() == yi.max():
            pr_diffs[i] = 0.0
            brier_diffs[i] = 0.0
            pr_a_vals[i] = 0.0
            continue
        pra = average_precision_score(yi, pa[idx])
        prb = average_precision_score(yi, pb[idx])
        pr_a_vals[i] = pra
        pr_diffs[i] = pra - prb
        brier_diffs[i] = brier_score_loss(yi, pa[idx]) - brier_score_loss(yi, pb[idx])

    p_two_sided = float(2.0 * min(np.mean(pr_diffs <= 0), np.mean(pr_diffs >= 0)))
    return {
        "n_bootstrap": n_boot,
        "pr_auc_a_ci95": [round(float(np.percentile(pr_a_vals, 2.5)), 5), round(float(np.percentile(pr_a_vals, 97.5)), 5)],
        "delta_pr_auc_mean": round(float(pr_diffs.mean()), 5),
        "delta_pr_auc_ci95": [round(float(np.percentile(pr_diffs, 2.5)), 5), round(float(np.percentile(pr_diffs, 97.5)), 5)],
        "delta_pr_auc_p_value": round(min(p_two_sided, 1.0), 6),
        "delta_brier_mean": round(float(brier_diffs.mean()), 5),
        "delta_brier_ci95": [round(float(np.percentile(brier_diffs, 2.5)), 5), round(float(np.percentile(brier_diffs, 97.5)), 5)],
    }


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI) between reference (train) and current (test) distributions."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return 0.0
    quantiles = np.unique(np.quantile(expected, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    e_counts, _ = np.histogram(expected, bins=quantiles)
    a_counts, _ = np.histogram(actual, bins=quantiles)
    e_pct = np.clip(e_counts / max(e_counts.sum(), 1), 1e-6, 1.0)
    a_pct = np.clip(a_counts / max(a_counts.sum(), 1), 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_drift_report(
    train_df: dict[str, np.ndarray],
    test_df: dict[str, np.ndarray],
    score_train: np.ndarray,
    score_test: np.ndarray,
) -> dict[str, Any]:
    """Temporal covariate + prediction drift report using PSI and two-sample KS test."""
    feature_drift = []
    for col, tr_vals in train_df.items():
        te_vals = test_df[col]
        psi = compute_psi(tr_vals, te_vals)
        ks_stat, ks_p = stats.ks_2samp(tr_vals, te_vals)
        severity = "high" if psi >= 0.25 else ("moderate" if psi >= 0.10 else "stable")
        feature_drift.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 6),
                "severity": severity,
                "train_mean": round(float(np.mean(tr_vals)), 4),
                "test_mean": round(float(np.mean(te_vals)), 4),
            }
        )
    feature_drift.sort(key=lambda x: x["psi"], reverse=True)
    score_psi = compute_psi(score_train, score_test)
    score_ks, score_ks_p = stats.ks_2samp(score_train, score_test)
    return {
        "prediction_score_drift": {
            "psi": round(score_psi, 4),
            "ks_stat": round(float(score_ks), 4),
            "ks_p_value": round(float(score_ks_p), 6),
            "severity": "high" if score_psi >= 0.25 else ("moderate" if score_psi >= 0.10 else "stable"),
            "train_mean_risk": round(float(np.mean(score_train)), 4),
            "test_mean_risk": round(float(np.mean(score_test)), 4),
        },
        "feature_drift": feature_drift,
    }
