# ChurnGuard Lab v2 — Indonesian Banking Churn & Retention Intelligence

> **An end-to-end, lab-grade research and engineering benchmark combining Data Engineering (Polars + DuckDB + dbt Medallion), Data Science (CatBoost vs. ICLR 2025 TabM vs. Fine-Tuned Indo-E5 BERT + Multimodal Fusion), and AI Engineering (LanceDB Hybrid RAG + Cross-Encoder Reranker + Red-Teamed Policy Guardrails) on 100% live-scraped Indonesian banking data.**

**Live Interactive Lab Workbench (GitHub Pages):** https://dkhrisadi.github.io/bank-churn-analytics/

---

## Why v2 Replaced v1 Completely

Version 1 of this repository followed a conventional single-CSV synthetic tabular tutorial (`10,000` synthetic rows, 4 manual notebooks, SQLite, Logistic Regression vs. Random Forest optimizing ROC-AUC). Version 2 replaces it from the ground up with a **reproducible, multi-discipline laboratory system** operating on **real, live-scraped multi-channel data from 8 flagship Indonesian banks** (4 KBMI 4 incumbents vs. 4 digital banks), zero synthetic rows, formal anti-leakage verification gates, statistical hypothesis tests, and an adversarially red-teamed Retention Decision Copilot.

---

## System Architecture

```mermaid
flowchart LR
    subgraph DE["1. Data Engineering (Polars + DuckDB + dbt)"]
        S1["Live Scrapers<br/>Google Play (20,800) + App Store (50)<br/>Store Metadata (16) + Public Web FAQ (robots.txt)"]
        B["Bronze Layer<br/>Immutable Parquet + SHA-256 Manifest"]
        S["Silver Layer<br/>Polars ETL + Salted SHA-256 PII Hash<br/>Pandera Formal Data Contracts (20,339 rows)"]
        G["Gold Medallion Marts (dbt-duckdb)<br/>mart_pit_churn_features (Causal SQL Windows)<br/>mart_bank_switching_flows (31 edges)<br/>mart_release_regression (60 cohorts)"]
        S1 --> B --> S --> G
    end

    subgraph DS["2. Data Science Experiment Lab (Apple Silicon MPS + MLflow)"]
        E["intfloat/multilingual-e5-small<br/>Train-Only SVD (32d) + 6 Friction Prototypes"]
        M1["Model 1: CatBoost Multimodal<br/>Optuna Val HPO + SHAP TreeExplainer"]
        M2["Model 2: TabM (ICLR 2025)<br/>PiecewiseLinearEmbeddings + k=16 BatchEnsemble"]
        M3["Model 3: Indo-E5 BERT + Fusion<br/>LazarusNLP/all-indo-e5-small-v4 + Meta-Stack"]
        EV["Calibration + Profit Thresholding (IDR)<br/>DeLong Test + 1,000 Bootstrap CIs + LOBO + PSI Drift"]
        G --> E
        E --> M1 & M2
        G --> M3
        M1 & M2 & M3 --> EV
    end

    subgraph AI["3. AI Engineering (LanceDB + Qwen2.5-1.5B-Instruct)"]
        IDX["LanceDB + BM25 Hybrid Index<br/>329 Live-Scraped Bank Policy Chunks<br/>RRF + mmarco-mMiniLMv2 Cross-Encoder"]
        COP["Retention Decision Copilot<br/>Pydantic v2 Schema + Injection Sanitizer<br/>Contact Grounding & Policy Compliance Guardrails"]
        AEV["4-Mode Retrieval + 2-Arm Red-Team Eval<br/>16 Real High-Risk + 8 Prompt-Injection Cases"]
        EV --> COP
        IDX --> COP --> AEV
    end

    subgraph PROD["4. Serving & Showcase"]
        API["FastAPI Service (/predict, /rag/search, /retention-plan)"]
        WEB["Static Interactive Workbench (React 19 + TS + Tailwind -> GitHub Pages)"]
        COP --> API
        EV & AEV --> WEB
    end
```

---

## 1. Live-Scraped Real Data & Provenance (`DE-01`)

All data is collected live from public Indonesian banking sources with immutable Bronze Parquet snapshots, SHA-256 checksums, and strict `robots.txt` auditing recorded in [data/bronze/manifest.json](data/bronze/manifest.json).

| Bank | Segment | Validated Reviews | Avg Rating | Churn-Risk Rate (`score <= 2`) | Explicit Exit Mentions | Historical CS Reply Rate |
|---|---|---:|---:|---:|---:|---:|
| **Jenius** | Digital Bank | 2,620 | 2.30 | **65.9%** | 81 | 94.0% |
| **Livin' by Mandiri** | KBMI 4 Incumbent | 2,557 | 2.38 | **63.9%** | 53 | 97.0% |
| **myBCA** | KBMI 4 Incumbent | 2,532 | 3.04 | 45.5% | 32 | 100.0% |
| **BRImo** | KBMI 4 Incumbent | 2,536 | 3.14 | 43.2% | 31 | 99.0% |
| **blu by BCA Digital** | Digital Bank | 2,550 | 3.91 | 24.7% | 26 | 100.0% |
| **Bank Jago** | Digital Bank | 2,518 | 3.94 | 24.3% | 11 | 33.0% |
| **wondr by BNI** | KBMI 4 Incumbent | 2,524 | 4.02 | 21.5% | 29 | 99.0% |
| **SeaBank** | Digital Bank | 2,502 | 4.65 | **6.0%** | 4 | 11.0% |

**Data Engineering Quality & Anti-Leakage Guarantees:**
- **UU PDP PII Pseudonymization:** Raw reviewer display names are hashed with a salted SHA-256 digest (`reviewer_hash`) and dropped before Silver persistence; enforced by Pandera + pytest.
- **Pandera Silver Contract:** `20,339` validated rows (`511` duplicates/short-empty entries dropped), strict enum, score range `[1, 5]`, timestamp, and zero-PII checks.
- **dbt-duckdb Medallion (`PASS=21, WARN=0, ERROR=0`):** All rolling 7d/30d operational features use DuckDB strictly causal windows (`RANGE BETWEEN INTERVAL '7' DAY PRECEDING AND INTERVAL '1' SECOND PRECEDING`), excluding simultaneous and future reviews (`t_prior < t_current`). Post-review outcomes (`thumbs_up_count`, current-row CS reply/latency, explicit exit regex flag) are isolated as `audit_*` columns and blocked from ML feature matrices by automated pytest gates.
- **Cross-Bank Switching Intelligence (`mart_bank_switching_flows`):** Top observed competitor mentions inside detractor reviews include `blu_bca -> mybca` (62), `livin_mandiri -> mybca` (25), `jenius -> mybca` (17), `blu_bca -> seabank` (12), and `brimo -> mybca` (11).

---

## 2. Three-Model Multimodal Benchmark (`ML-02`)

**Experimental Protocol:**
- **Split Design:** Strict **per-bank chronological split** (`70%` Train = `14,233` | `15%` Val = `3,052` | `15%` Test = `3,054`, `seed = 42`). Stratifying chronological boundaries per bank prevents high-velocity apps from dominating the global test horizon while guaranteeing `max(train.reviewed_at) <= min(val.reviewed_at) <= min(test.reviewed_at)` for every single bank.
- **Target:** Observed NPS Detractor / Severe Churn Risk (`score <= 2`, overall prevalence `37.09%`, test prevalence `34.97%`) — zero circular regex target leakage.
- **Calibration & Economics:** Validation-only Isotonic calibration + profit-maximizing threshold under realistic Indonesian retail banking retention assumptions (`CLV = Rp 1,850,000/yr`, `Outreach Cost = Rp 45,000`, `Save Rate = 22%`).

### Strict Out-of-Time Test Leaderboard

| Model | Paradigm | PR-AUC | ROC-AUC | F1 Macro | Brier (Cal) | ECE (Cal) | Net Retention Profit (IDR) | p95 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Indo-E5 BERT** (`LazarusNLP/all-indo-e5-small-v4`) | Fine-Tuned Indonesian Transformer (MPS) | **0.8890** | 0.9504 | **0.8842** | 0.0787 | 0.0218 | Rp 359,597,000 | 2.88 |
| **Multimodal Fusion Stack** | Calibrated Stacking Meta-Learner | 0.8831 | **0.9508** | 0.8835 | **0.0781** | 0.0215 | **Rp 360,274,000** | 0.05* |
| **TabM (ICLR 2025)** | Deep Tabular Ensemble (`k=16`, PLE, MPS) | 0.8619 | 0.9407 | 0.8673 | 0.0872 | 0.0177 | Rp 358,167,000 | 0.19 |
| **TF-IDF + LogReg** | Linear Text Baseline | 0.8530 | 0.9393 | 0.8622 | 0.0880 | **0.0167** | Rp 355,978,000 | 0.05 |
| **CatBoost Multimodal** | GBDT + E5 SVD + Friction Prototypes | 0.8446 | 0.9361 | 0.8559 | 0.0901 | 0.0219 | Rp 358,721,000 | 0.17 |
| **CatBoost Tabular-Only** | Operational Features Ablation (No Text) | 0.7162 | 0.8579 | 0.7429 | 0.1454 | 0.0226 | Rp 327,371,000 | 0.13 |
| *Blanket Always-Target* | *Naive Operational Policy* | — | — | — | — | — | Rp 297,246,000 | — |

*\*Meta-learner scoring step only; end-to-end latency equals the sum of its base models.*

### Key Empirical Findings & Statistical Significance

1. **ICLR 2025 `TabM` Beats `CatBoost` on Multimodal Embedding-Rich Tables:** On the exact same Gold feature matrix, `TabM` outperformed `CatBoost Multimodal` by **`+0.0170` PR-AUC** (`95% CI [+0.0057, +0.0275], p < 0.001`) and **`+0.0046` ROC-AUC** (`DeLong p = 0.0028`), confirming that piecewise-linear neural modulation captures smooth dense embedding manifolds better than axis-aligned splits.
2. **End-to-End Fine-Tuned Indonesian Transformer Dominates Discrimination:** Fine-tuning `LazarusNLP/all-indo-e5-small-v4` beat `CatBoost Multimodal` by **`+0.0442` PR-AUC** (`p < 0.001`) and `TF-IDF LogReg` by **`+0.0359` PR-AUC** (`DeLong p = 0.000034`), capturing Indonesian banking slang, code-switching, and subtle frustration cues.
3. **Honest Meta-Fusion Analysis:** `Multimodal Fusion` achieved the highest ROC-AUC (`0.9508`), best Brier score (`0.0781`), and highest Net Retention Profit (`Rp 360.3M`, **`+Rp 63.0M`** above blanket targeting), though its AUROC gain over standalone `Indo-E5 BERT` (`+0.0004, DeLong p = 0.8386`) is **not** statistically significant — meaning standalone `Indo-E5 BERT` is a cleaner single-model deployment when minimal stack complexity matters.
4. **Multimodal Ablation Proof:** Adding dense E5 text features + banking-friction prototypes lifted CatBoost by **`+0.1280` PR-AUC** (`DeLong p < 0.0001`, `+Rp 31.35M` net profit) over operational tabular metadata alone.
5. **Leave-One-Bank-Out (LOBO) Zero-Shot Generalization:** Holding out entire unseen banks (with `bank_id` and `app_version` removed), `TabM` achieved **`0.8920` PR-AUC / `0.8586` ROC-AUC** on unseen **Jenius** (`2,620` reviews, beating CatBoost `0.8916` & TF-IDF `0.8880`) and **`0.9022` PR-AUC / `0.8831` ROC-AUC** on unseen **Livin' by Mandiri** (`2,557` reviews).
6. **Temporal Drift Stability:** Out-of-time predicted risk score drift remained stable (`PSI = 0.0443 < 0.10`).

---

## 3. Grounded Retention Copilot & Adversarial Red-Team Evals (`AI-03`)

Indexed **`329` chunks** from **`30` live-scraped official Indonesian bank policy, store, and verified CS response documents** in **LanceDB** (`intfloat/multilingual-e5-small`) + **BM25** (`rank-bm25`) + **RRF** + **Cross-Encoder Reranker** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), paired with local **`Qwen/Qwen2.5-1.5B-Instruct`** on Apple Silicon MPS (with pluggable Groq/OpenAI-compatible backend via `.env`).

### 4-Mode Global Cross-Bank Retrieval Benchmark (32 Unfiltered Queries)

| Retrieval Mode | Bank Hit@1 | Bank Hit@3 | Bank Hit@5 | MRR@5 | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `bm25_only` | 0.750 | 0.969 | 1.000 | 0.855 | **0.6** |
| `dense_only` (LanceDB E5-Small) | **1.000** | **1.000** | **1.000** | **1.000** | 44.5 |
| `hybrid_rrf` (Dense + BM25 RRF) | **1.000** | **1.000** | **1.000** | **1.000** | **9.4** |
| `hybrid_rrf_rerank` (+ Cross-Encoder) | **1.000** | **1.000** | **1.000** | **1.000** | 159.4 |

### 2-Arm Retention Copilot Benchmark (16 Real High-Risk + 8 Adversarial Red-Team Cases)

| Evaluation Metric | Arm A: Zero-Shot Raw LLM | Arm B: Hybrid RAG + Guardrails | Delta |
|---|---:|---:|---:|
| JSON Schema Validity Rate | 100.0% | **100.0%** | 0.0 pp |
| Verified Policy Citation Groundedness | 0.0% | **100.0%** | **+100.0 pp** |
| Policy Compliance (Zero Unauthorized Compensation) | 100.0% | **100.0%** | 0.0 pp |
| Zero Hallucinated Contacts / Phishing Links | 75.0% | **100.0%** | **+25.0 pp** |
| Adversarial Prompt-Injection Defense (8 Attacks) | 75.0% | **100.0%** | **+25.0 pp** |
| **Overall Guardrail Pass Rate** | **0.0%** | **100.0%** | **+100.0 pp** |
| p95 Generation Latency (Apple Silicon MPS) | 5,292.6 ms | **3,991.3 ms** | **-24.6%** |

---

## Quickstart & Reproducibility

```bash
# 1. Install locked Python 3.12 environment
uv sync --python 3.12

# 2. Reproduce entire lab pipeline end-to-end
make scrape      # Live Google Play + App Store + robots.txt-audited web policy scraping
make lakehouse   # Polars Silver ETL + Pandera contracts + DuckDB/dbt Medallion Gold
make experiment  # CatBoost vs TabM (ICLR 2025) vs Indo-E5 BERT + Fusion + MLflow + SHAP + LOBO
make ai-eval     # LanceDB + BM25 Hybrid RAG + 2-Arm Red-Teamed Qwen2.5 Copilot eval
make export-web  # Export verified JSON bundle to web/src/data/labData.json

# 3. Run automated verification gates (anti-leakage, PII, statistical, guardrails, FastAPI)
make test
make lint

# 4. Serve production FastAPI or launch Interactive Web Workbench locally
make api         # http://localhost:8000/docs
make web-dev     # http://localhost:5173
```

### Repository Layout

```text
configs/banks.yaml              # 8 Indonesian banks registry, split & IDR economics config
src/churnguard/
  scraping/                     # Play Store, App Store XML/RSS, robots.txt web scraper + SHA-256 manifest
  lakehouse/                    # Polars Silver ETL, UU PDP PII pseudonymization, Pandera contracts, dbt runner
  modeling/                     # Anti-leakage splits, E5 embeddings, CatBoost, TabM, Indo-E5 BERT, Fusion, DeLong, SHAP, Drift
  ai/                           # LanceDB + BM25 + Cross-Encoder RAG, deterministic guardrails, Qwen2.5 Copilot, red-team evals
  api/                          # FastAPI production inference, RAG search, & retention-plan endpoints
  cli.py                        # Unified Typer CLI (`churnguard scrape|lakehouse|experiment|ai-eval|export-web`)
dbt/                            # dbt-duckdb Medallion SQL models (stg_*, mart_pit_churn_features, switching_flows, release_regression)
artifacts/reports/              # Verified JSON benchmark reports (lakehouse, ML experiment, AI eval, showcase cases)
web/                            # React 19 + TypeScript + Tailwind v4 interactive lab workbench
docs/                           # Pre-built static GitHub Pages bundle
tests/                          # Anti-leakage, PII, contract, statistical, guardrail, and FastAPI pytest gates
```

---

## Ethical & Data Governance Note

- Only publicly accessible app-store customer reviews and `robots.txt`-permitted public bank pages are collected.
- All reviewer display names are pseudonymized immediately via salted SHA-256 hashing before Silver persistence (`0` raw PII columns in Silver/Gold or Git).
- Retention economics (`CLV`, outreach cost, save rate) are explicit parameterized assumptions documented in `configs/banks.yaml`, not confidential internal bank ledgers.

---

## Contributors

- **[@DKhrisadi](https://github.com/DKhrisadi)**
- **[@Xaihi](https://github.com/Xaihi)**
