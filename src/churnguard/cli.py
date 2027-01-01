"""Unified Typer CLI for reproducing every lab stage: scrape -> lakehouse -> train -> ai-eval -> export."""

from __future__ import annotations

import json

import typer
from rich.console import Console

from churnguard.config import PATHS

app = typer.Typer(name="churnguard", help="ChurnGuard Lab v2 — End-to-End Banking Churn & Retention Lab")
console = Console()


@app.command()
def scrape(play_per_bank: int = 2500, ios_pages: int = 10) -> None:
    """Run live multi-source scraper (Google Play, App Store, Official Bank Web Pages)."""
    from churnguard.scraping.pipeline import run_scraping_pipeline

    run_scraping_pipeline(play_reviews_per_bank=play_per_bank, app_store_pages=ios_pages)


@app.command()
def lakehouse() -> None:
    """Run Polars Silver ETL + Pandera Contracts + DuckDB/dbt Medallion Gold build & tests."""
    from churnguard.lakehouse.pipeline import run_lakehouse_pipeline

    run_lakehouse_pipeline()


@app.command()
def experiment() -> None:
    """Run 3-model multimodal benchmark (CatBoost vs TabM vs IndoBERT + Fusion), DeLong, Bootstrap, SHAP, LOBO, Drift."""
    from churnguard.modeling.experiment import run_modeling_experiment

    run_modeling_experiment()


@app.command("ai-eval")
def ai_eval() -> None:
    """Build LanceDB + BM25 Hybrid RAG index and run 4-mode retrieval + 2-arm red-teamed Copilot benchmark."""
    from churnguard.ai.eval_harness import run_ai_evaluation_pipeline

    run_ai_evaluation_pipeline()


@app.command("export-web")
def export_web() -> None:
    """Bundle verified JSON lab reports into web/src/data/labData.json for the static GitHub Pages showcase."""
    PATHS.ensure_dirs()
    manifest = json.loads((PATHS.bronze / "manifest.json").read_text(encoding="utf-8"))
    lakehouse_rep = json.loads((PATHS.reports_dir / "lakehouse_quality_report.json").read_text(encoding="utf-8"))
    exp_rep = json.loads((PATHS.reports_dir / "experiment_benchmark.json").read_text(encoding="utf-8"))
    ai_rep = json.loads((PATHS.reports_dir / "ai_eval_report.json").read_text(encoding="utf-8"))
    cases = json.loads((PATHS.reports_dir / "showcase_cases.json").read_text(encoding="utf-8"))

    bundle = {
        "manifest": manifest,
        "lakehouse": lakehouse_rep,
        "experiment": exp_rep,
        "ai_eval": ai_rep,
        "showcase_cases": cases,
    }
    out = PATHS.web_data_dir / "labData.json"
    out.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]Exported verified lab bundle -> {out} ({out.stat().st_size / 1024:.1f} KB)[/green]")


@app.command()
def run_all() -> None:
    """Run the complete end-to-end lab pipeline."""
    scrape()
    lakehouse()
    experiment()
    ai_eval()
    export_web()


if __name__ == "__main__":
    app()
