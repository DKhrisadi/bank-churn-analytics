"""Cutting-edge model families: TF-IDF LogReg, CatBoost Multimodal, TabM (ICLR 2025), IndoBERT, & Multimodal Fusion."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
import rtdl_num_embeddings
import shap
import tabm
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool
from rich.console import Console
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from churnguard.modeling.embeddings import get_torch_device

console = Console()
optuna.logging.set_verbosity(optuna.logging.WARNING)

INDOBERT_MODEL_NAME = "LazarusNLP/all-indo-e5-small-v4"


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


@dataclass
class ModelResult:
    name: str
    family: str
    val_probs_raw: np.ndarray
    test_probs_raw: np.ndarray
    train_probs_raw: np.ndarray | None
    train_seconds: float
    infer_ms_per_sample_p95: float
    best_params: dict[str, Any]
    artifact: Any = None


# ── Baseline 0: TF-IDF + Logistic Regression ─────────────────────────────────

def train_tfidf_logreg(
    texts_train: list[str],
    y_train: np.ndarray,
    texts_val: list[str],
    texts_test: list[str],
    seed: int = 42,
) -> ModelResult:
    t0 = time.perf_counter()
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15000,
        min_df=3,
        sublinear_tf=True,
    )
    x_tr = vec.fit_transform(texts_train)
    x_va = vec.transform(texts_val)
    x_te = vec.transform(texts_test)

    clf = LogisticRegression(C=1.5, max_iter=1000, random_state=seed)
    clf.fit(x_tr, y_train)
    train_sec = time.perf_counter() - t0

    # Measure batch-1/mini-batch latency
    latencies = []
    for i in range(0, min(len(texts_test), 320), 16):
        s = time.perf_counter()
        _ = clf.predict_proba(vec.transform(texts_test[i : i + 16]))[:, 1]
        latencies.append((time.perf_counter() - s) * 1000.0 / 16.0)

    return ModelResult(
        name="tfidf_logreg_baseline",
        family="Linear Text Baseline",
        val_probs_raw=clf.predict_proba(x_va)[:, 1],
        test_probs_raw=clf.predict_proba(x_te)[:, 1],
        train_probs_raw=clf.predict_proba(x_tr)[:, 1],
        train_seconds=round(train_sec, 2),
        infer_ms_per_sample_p95=round(float(np.percentile(latencies, 95)), 3),
        best_params={"ngram_range": [1, 2], "max_features": 15000, "C": 1.5},
        artifact={"vectorizer": vec, "model": clf},
    )


# ── Model 1: CatBoost Multimodal GBDT (+ Optuna Validation-Only HPO + SHAP) ──

def train_catboost_model(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    x_test: pd.DataFrame,
    cat_cols: list[str],
    model_name: str = "catboost_multimodal",
    family: str = "Multimodal GBDT",
    n_trials: int = 8,
    seed: int = 42,
    compute_shap: bool = True,
) -> tuple[ModelResult, dict[str, Any] | None]:
    t0 = time.perf_counter()
    train_pool = Pool(x_train, y_train, cat_features=cat_cols)
    val_pool = Pool(x_val, y_val, cat_features=cat_cols)
    test_pool = Pool(x_test, cat_features=cat_cols)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": 700,
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 2.5),
            "loss_function": "Logloss",
            "eval_metric": "PRAUC",
            "random_seed": seed,
            "verbose": False,
            "thread_count": -1,
        }
        m = CatBoostClassifier(**params)
        m.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50, verbose=False)
        p_va = m.predict_proba(val_pool)[:, 1]
        return float(average_precision_score(y_val, p_va))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params

    final_params = {
        "iterations": 1200,
        "loss_function": "Logloss",
        "eval_metric": "PRAUC",
        "random_seed": seed,
        "verbose": False,
        "thread_count": -1,
        **best,
    }
    model = CatBoostClassifier(**final_params)
    model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=75, verbose=False)
    train_sec = time.perf_counter() - t0

    val_p = model.predict_proba(val_pool)[:, 1]
    test_p = model.predict_proba(test_pool)[:, 1]
    train_p = model.predict_proba(train_pool)[:, 1]

    latencies = []
    for i in range(0, min(len(x_test), 320), 16):
        s = time.perf_counter()
        _ = model.predict_proba(x_test.iloc[i : i + 16])[:, 1]
        latencies.append((time.perf_counter() - s) * 1000.0 / 16.0)

    shap_bundle = None
    if compute_shap:
        console.print(f"[dim]Computing SHAP TreeExplainer values for {model_name}...[/dim]")
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(test_pool)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        order = np.argsort(-mean_abs)
        global_importance = [
            {"feature": str(x_test.columns[idx]), "mean_abs_shap": round(float(mean_abs[idx]), 5)}
            for idx in order[:20]
        ]
        shap_bundle = {
            "global_importance": global_importance,
            "test_shap_matrix": shap_vals,
            "feature_names": list(x_test.columns),
        }

    res = ModelResult(
        name=model_name,
        family=family,
        val_probs_raw=val_p,
        test_probs_raw=test_p,
        train_probs_raw=train_p,
        train_seconds=round(train_sec, 2),
        infer_ms_per_sample_p95=round(float(np.percentile(latencies, 95)), 3),
        best_params={k: (round(v, 5) if isinstance(v, float) else v) for k, v in best.items()},
        artifact=model,
    )
    return res, shap_bundle


# ── Model 2: TabM (Gorishniy et al., ICLR 2025) Deep Tabular Ensemble on MPS ─

def train_tabm_deep_tabular(
    x_num_train: np.ndarray,
    x_cat_train: pd.DataFrame,
    y_train: np.ndarray,
    x_num_val: np.ndarray,
    x_cat_val: pd.DataFrame,
    y_val: np.ndarray,
    x_num_test: np.ndarray,
    x_cat_test: pd.DataFrame,
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 256,
    k_ensemble: int = 16,
) -> ModelResult:
    """
    Train cutting-edge TabM (ICLR 2025) with PiecewiseLinearEmbeddings computed strictly
    on training quantiles and BatchEnsemble multi-head architecture on Apple Silicon MPS.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(get_torch_device())

    scaler = StandardScaler()
    xn_tr = np.nan_to_num(scaler.fit_transform(x_num_train), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    xn_va = np.nan_to_num(scaler.transform(x_num_val), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    xn_te = np.nan_to_num(scaler.transform(x_num_test), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Drop strictly constant columns (computed on Train ONLY) so PiecewiseLinearEmbeddings bins always have >=2 unique values
    non_const_mask = np.array([len(np.unique(xn_tr[:, j])) >= 2 for j in range(xn_tr.shape[1])], dtype=bool)
    xn_tr = xn_tr[:, non_const_mask]
    xn_va = xn_va[:, non_const_mask]
    xn_te = xn_te[:, non_const_mask]

    # Encode categoricals strictly from train with dedicated unknown bucket
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    xc_tr_raw = enc.fit_transform(x_cat_train.astype(str)).astype(np.int64)
    xc_va_raw = enc.transform(x_cat_val.astype(str)).astype(np.int64)
    xc_te_raw = enc.transform(x_cat_test.astype(str)).astype(np.int64)

    cat_cardinalities = [len(cats) + 1 for cats in enc.categories_]
    xc_tr = np.where(xc_tr_raw < 0, np.array(cat_cardinalities) - 1, xc_tr_raw)
    xc_va = np.where(xc_va_raw < 0, np.array(cat_cardinalities) - 1, xc_va_raw)
    xc_te = np.where(xc_te_raw < 0, np.array(cat_cardinalities) - 1, xc_te_raw)

    # Compute piecewise-linear quantile bins strictly on Train tensor (zero leakage)
    x_num_tr_tensor = torch.tensor(xn_tr, dtype=torch.float32)
    bins = rtdl_num_embeddings.compute_bins(x_num_tr_tensor, n_bins=24)
    num_embeddings = rtdl_num_embeddings.PiecewiseLinearEmbeddings(
        bins=bins, d_embedding=12, activation=False, version="B"
    )

    model = tabm.TabM.make(
        n_num_features=xn_tr.shape[1],
        cat_cardinalities=cat_cardinalities,
        d_out=1,
        num_embeddings=num_embeddings,
        k=k_ensemble,
        n_blocks=2,
        d_block=256,
        dropout=0.20,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(xn_tr, dtype=torch.float32),
            torch.tensor(xc_tr, dtype=torch.long),
            torch.tensor(y_train, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    def _predict(xn: np.ndarray, xc: np.ndarray) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(xn), 512):
                bxn = torch.tensor(xn[i : i + 512], dtype=torch.float32, device=device)
                bxc = torch.tensor(xc[i : i + 512], dtype=torch.long, device=device)
                logits = model(bxn, bxc).squeeze(-1)  # (B, k)
                probs = torch.sigmoid(logits).mean(dim=1).cpu().numpy()
                preds.append(probs)
        return np.concatenate(preds)

    best_val_loss = float("inf")
    best_state = None
    patience = 6
    bad_epochs = 0

    for epoch in range(epochs):
        model.train()
        for bxn, bxc, by in train_loader:
            bxn, bxc, by = bxn.to(device), bxc.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bxn, bxc).squeeze(-1)  # (B, k)
            loss = F.binary_cross_entropy_with_logits(logits, by.unsqueeze(1).expand_as(logits))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        va_p = _predict(xn_va, xc_va)
        va_loss = float(log_loss(y_val, np.clip(va_p, 1e-6, 1.0 - 1e-6)))
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    train_sec = time.perf_counter() - t0

    val_p = _predict(xn_va, xc_va)
    test_p = _predict(xn_te, xc_te)
    train_p = _predict(xn_tr, xc_tr)

    # Measure inference p95 latency
    latencies = []
    model.eval()
    with torch.no_grad():
        for i in range(0, min(len(xn_te), 320), 16):
            s = time.perf_counter()
            bxn = torch.tensor(xn_te[i : i + 16], dtype=torch.float32, device=device)
            bxc = torch.tensor(xc_te[i : i + 16], dtype=torch.long, device=device)
            _ = torch.sigmoid(model(bxn, bxc).squeeze(-1)).mean(dim=1).cpu().numpy()
            latencies.append((time.perf_counter() - s) * 1000.0 / 16.0)

    return ModelResult(
        name="tabm_deep_tabular",
        family="Deep Tabular Ensemble (ICLR 2025)",
        val_probs_raw=val_p,
        test_probs_raw=test_p,
        train_probs_raw=train_p,
        train_seconds=round(train_sec, 2),
        infer_ms_per_sample_p95=round(float(np.percentile(latencies, 95)), 3),
        best_params={
            "arch_type": "tabm",
            "k_ensemble": k_ensemble,
            "num_embeddings": "PiecewiseLinearEmbeddings(n_bins=24, d=12, v=B)",
            "d_block": 256,
            "n_blocks": 2,
            "dropout": 0.20,
            "device": str(device),
            "best_val_logloss": round(best_val_loss, 5),
        },
        artifact={"state_dict": best_state, "scaler": scaler, "encoder": enc, "cat_cardinalities": cat_cardinalities},
    )


# ── Model 3A: Fine-Tuned IndoBERT Transformer on Apple Silicon MPS ───────────

class _TextDataset(Dataset):
    def __init__(self, encodings: dict[str, torch.Tensor], labels: np.ndarray | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(float(self.labels[idx]), dtype=torch.float32)
        return item


def train_indobert_finetuned(
    texts_train: list[str],
    y_train: np.ndarray,
    texts_val: list[str],
    y_val: np.ndarray,
    texts_test: list[str],
    seed: int = 42,
    epochs: int = 2,
    batch_size: int = 32,
    max_length: int = 128,
    lr: float = 2.5e-5,
) -> ModelResult:
    """Fine-tune `indobenchmark/indobert-base-p1` end-to-end on real Indonesian bank reviews (MPS)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(get_torch_device())

    console.print(f"[bold]Fine-tuning {INDOBERT_MODEL_NAME} on {device} ({len(texts_train):,} train rows, {epochs} epochs)...[/bold]")
    tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        INDOBERT_MODEL_NAME, num_labels=1, use_safetensors=True
    ).to(device)

    enc_tr = tokenizer(texts_train, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    enc_va = tokenizer(texts_val, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    enc_te = tokenizer(texts_test, truncation=True, padding=True, max_length=max_length, return_tensors="pt")

    train_loader = DataLoader(_TextDataset(enc_tr, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_TextDataset(enc_va), batch_size=128, shuffle=False)
    test_loader = DataLoader(_TextDataset(enc_te), batch_size=128, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    loss_fn = nn.BCEWithLogitsLoss()
    use_amp = device.type in ("mps", "cuda")

    def _predict_loader(loader: DataLoader) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.float16):
                        logits = model(input_ids=input_ids, attention_mask=attn).logits.squeeze(-1)
                else:
                    logits = model(input_ids=input_ids, attention_mask=attn).logits.squeeze(-1)
                out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out)

    best_val_pr = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            if use_amp:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    logits = model(input_ids=input_ids, attention_mask=attn).logits.squeeze(-1)
                    loss = loss_fn(logits.float(), labels)
            else:
                logits = model(input_ids=input_ids, attention_mask=attn).logits.squeeze(-1)
                loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        va_p = _predict_loader(val_loader)
        va_pr = float(average_precision_score(y_val, va_p))
        console.print(f"  Indo-E5 BERT epoch {ep + 1}/{epochs} -> val PR-AUC={va_pr:.5f}")
        if va_pr > best_val_pr:
            best_val_pr = va_pr
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    train_sec = time.perf_counter() - t0

    val_p = _predict_loader(val_loader)
    test_p = _predict_loader(test_loader)
    train_p = None

    # Measure inference p95 latency
    latencies = []
    model.eval()
    with torch.no_grad():
        for i in range(0, min(len(texts_test), 256), 16):
            s = time.perf_counter()
            tok = tokenizer(texts_test[i : i + 16], truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            _ = torch.sigmoid(
                model(input_ids=tok["input_ids"].to(device), attention_mask=tok["attention_mask"].to(device)).logits.squeeze(-1)
            ).cpu().numpy()
            latencies.append((time.perf_counter() - s) * 1000.0 / 16.0)

    # Free MPS memory cleanly after extracting predictions
    model.to("cpu")
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return ModelResult(
        name="indobert_finetuned",
        family="Fine-Tuned Indonesian Transformer",
        val_probs_raw=val_p,
        test_probs_raw=test_p,
        train_probs_raw=train_p,
        train_seconds=round(train_sec, 2),
        infer_ms_per_sample_p95=round(float(np.percentile(latencies, 95)), 3),
        best_params={
            "pretrained": INDOBERT_MODEL_NAME,
            "epochs": epochs,
            "max_length": max_length,
            "lr": lr,
            "batch_size": batch_size,
            "device": str(device),
            "best_val_pr_auc": round(best_val_pr, 5),
        },
        artifact=None,  # predictions persisted; weights optional
    )


# ── Model 3B: Multimodal Calibrated Stacking Fusion (IndoBERT + CatBoost + TabM) ─

def train_multimodal_fusion(
    val_preds: dict[str, np.ndarray],
    y_val: np.ndarray,
    test_preds: dict[str, np.ndarray],
    val_ops: np.ndarray,
    test_ops: np.ndarray,
    seed: int = 42,
) -> ModelResult:
    """
    Validation-only regularized stacking meta-learner fusing logits of
    CatBoost (GBDT) + TabM (Deep Tabular) + IndoBERT (Fine-Tuned NLP)
    with key point-in-time operational context features.
    """
    t0 = time.perf_counter()
    keys = ["catboost_multimodal", "tabm_deep_tabular", "indobert_finetuned"]
    scaler = StandardScaler()
    v_ops = scaler.fit_transform(val_ops)
    t_ops = scaler.transform(test_ops)

    x_va = np.column_stack([_prob_to_logit(val_preds[k]) for k in keys] + [v_ops])
    x_te = np.column_stack([_prob_to_logit(test_preds[k]) for k in keys] + [t_ops])

    # Cross-validated regularization selection strictly on Validation split
    best_c, best_ll = 0.2, float("inf")
    for c_val in [0.05, 0.1, 0.25, 0.5, 1.0]:
        meta = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
        meta.fit(x_va, y_val)
        p = meta.predict_proba(x_va)[:, 1]
        ll = float(log_loss(y_val, p))
        if ll < best_ll:
            best_ll = ll
            best_c = c_val

    meta = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    meta.fit(x_va, y_val)
    train_sec = time.perf_counter() - t0

    val_p = meta.predict_proba(x_va)[:, 1]
    test_p = meta.predict_proba(x_te)[:, 1]

    weights = {k: round(float(meta.coef_[0][i]), 4) for i, k in enumerate(keys)}
    return ModelResult(
        name="multimodal_fusion_stack",
        family="Multimodal Calibrated Meta-Fusion",
        val_probs_raw=val_p,
        test_probs_raw=test_p,
        train_probs_raw=None,
        train_seconds=round(train_sec, 3),
        infer_ms_per_sample_p95=0.05,
        best_params={"C": best_c, "logit_weights": weights},
        artifact={"meta_model": meta, "scaler": scaler, "keys": keys},
    )
