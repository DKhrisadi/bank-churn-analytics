"""Bronze -> Silver Polars ETL + DuckDB loader + dbt Medallion execution & data quality ledger."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from typing import Any

import duckdb
import polars as pl
from rich.console import Console

from churnguard.config import PATHS, load_config
from churnguard.lakehouse.contracts import pseudonymize_reviewer, validate_silver_reviews

console = Console()


def _parse_utc_timestamp(col_name: str) -> pl.Expr:
    """Parse mixed ISO8601 timestamps (naive Play Store + tz-aware App Store) into UTC Datetime."""
    s = pl.col(col_name).cast(pl.String)
    return (
        pl.coalesce(
            [
                s.str.to_datetime("%Y-%m-%dT%H:%M:%S%z", strict=False).dt.convert_time_zone("UTC"),
                s.str.to_datetime("%Y-%m-%dT%H:%M:%S%.f%z", strict=False).dt.convert_time_zone("UTC"),
                s.str.to_datetime("%Y-%m-%dT%H:%M:%S", strict=False).dt.replace_time_zone("UTC"),
                s.str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).dt.replace_time_zone("UTC"),
                s.str.to_datetime("%Y-%m-%dT%H:%M:%S%.f", strict=False).dt.replace_time_zone("UTC"),
            ]
        )
    )


def build_silver_tables() -> dict[str, Any]:
    """Ingest immutable Bronze Parquets with Polars, pseudonymize PII, validate Pandera contracts, load DuckDB."""
    PATHS.ensure_dirs()
    cfg = load_config()
    bank_aliases = {b["bank_id"]: b["aliases"] for b in cfg["banks"]}

    play_df = pl.read_parquet(PATHS.bronze / "play_store_reviews.parquet")
    ios_df = pl.read_parquet(PATHS.bronze / "app_store_reviews.parquet")
    meta_df = pl.read_parquet(PATHS.bronze / "bank_app_metadata.parquet")
    policy_df = pl.read_parquet(PATHS.bronze / "bank_policy_docs.parquet")

    def _cast_base(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            [
                pl.col("review_id").cast(pl.String),
                pl.col("bank_id").cast(pl.String),
                pl.col("platform").cast(pl.String),
                pl.col("store_app_id").cast(pl.String),
                pl.col("user_name_raw").cast(pl.String),
                pl.col("content").cast(pl.String).fill_null(""),
                pl.col("score").cast(pl.Int64),
                pl.col("thumbs_up_count").cast(pl.Int64).fill_null(0),
                pl.col("app_version").cast(pl.String),
                pl.col("reviewed_at").cast(pl.String),
                pl.col("reply_content").cast(pl.String),
                pl.col("replied_at").cast(pl.String),
                pl.col("scraped_at_utc").cast(pl.String),
            ]
        )

    raw_union = pl.concat([_cast_base(play_df), _cast_base(ios_df)], how="vertical")
    raw_count = raw_union.height

    # Clean, deduplicate, pseudonymize PII, drop corrupted/null-score rows
    cleaned = (
        raw_union.with_columns(
            [
                _parse_utc_timestamp("reviewed_at").alias("reviewed_at"),
                _parse_utc_timestamp("replied_at").alias("replied_at"),
                _parse_utc_timestamp("scraped_at_utc").alias("scraped_at_utc"),
                pl.col("content").str.replace_all(r"\s+", " ").str.strip_chars().alias("content"),
            ]
        )
        .filter(
            pl.col("review_id").is_not_null()
            & pl.col("score").is_between(1, 5)
            & pl.col("reviewed_at").is_not_null()
            & (pl.col("content").str.len_chars() >= 3)
        )
        .sort(["reviewed_at", "review_id"])
        .unique(subset=["review_id"], keep="last")
        .sort(["reviewed_at", "review_id"])
    )

    # Pseudonymize user_name_raw -> reviewer_hash, then drop user_name_raw immediately
    hashes = [
        pseudonymize_reviewer(u, b)
        for u, b in zip(cleaned["user_name_raw"].to_list(), cleaned["bank_id"].to_list())
    ]
    silver_reviews = cleaned.with_columns(pl.Series("reviewer_hash", hashes)).drop("user_name_raw")

    # Formal Pandera contract check
    contract_report = validate_silver_reviews(silver_reviews)
    console.print(
        f"[green]Pandera Silver contract PASSED:[/green] "
        f"{contract_report['rows_validated']:,} rows (dropped {raw_count - silver_reviews.height:,} empty/dup)"
    )

    # Write Silver Parquets
    silver_reviews_path = PATHS.silver / "silver_reviews.parquet"
    silver_meta_path = PATHS.silver / "silver_bank_metadata.parquet"
    silver_policy_path = PATHS.silver / "silver_policy_docs.parquet"

    silver_reviews.write_parquet(silver_reviews_path)
    meta_df.write_parquet(silver_meta_path)
    policy_df.write_parquet(silver_policy_path)

    # Build bank alias reference table for switching flow SQL
    alias_rows = [
        {"target_bank_id": bid, "alias": alias.lower()}
        for bid, aliases in bank_aliases.items()
        for alias in aliases
    ]
    alias_df = pl.DataFrame(alias_rows)

    # Load into DuckDB raw schema for dbt
    con = duckdb.connect(str(PATHS.duckdb_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw;")
    con.execute("CREATE SCHEMA IF NOT EXISTS analytics;")
    con.execute(
        f"CREATE OR REPLACE TABLE raw.silver_reviews AS SELECT * FROM read_parquet('{silver_reviews_path}');"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw.silver_bank_metadata AS SELECT * FROM read_parquet('{silver_meta_path}');"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw.silver_policy_docs AS SELECT * FROM read_parquet('{silver_policy_path}');"
    )
    con.register("alias_df_view", alias_df.to_arrow())
    con.execute("CREATE OR REPLACE TABLE raw.bank_aliases AS SELECT * FROM alias_df_view;")
    con.close()

    return {
        "raw_union_rows": raw_count,
        "silver_rows": silver_reviews.height,
        "dropped_rows": raw_count - silver_reviews.height,
        "contract_report": contract_report,
    }


def run_dbt_medallion() -> dict[str, Any]:
    """Execute dbt build (run + test) to materialize Silver/Gold marts and enforce SQL quality gates."""
    dbt_bin = str(PATHS.root / ".venv" / "bin" / "dbt")
    cmd = [dbt_bin, "build", "--project-dir", str(PATHS.dbt_dir), "--profiles-dir", str(PATHS.dbt_dir)]
    console.print(f"[bold]Running dbt Medallion build & tests:[/bold] {' '.join(cmd)}")
    env = {**os.environ, "CHURNGUARD_DUCKDB_PATH": str(PATHS.duckdb_path)}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        console.print("[red]dbt build failed![/red]")
        console.print(proc.stdout)
        console.print(proc.stderr)
        sys.exit(proc.returncode)
    console.print(proc.stdout)

    # Export Gold marts to Parquet for fast downstream Polars/PyTorch/FastAPI consumption
    con = duckdb.connect(str(PATHS.duckdb_path), read_only=True)
    gold_exports = {}
    for mart in ["mart_pit_churn_features", "mart_bank_switching_flows", "mart_release_regression"]:
        out_path = PATHS.gold / f"{mart}.parquet"
        con.execute(f"COPY (SELECT * FROM analytics.{mart}) TO '{out_path}' (FORMAT PARQUET);")
        cnt = con.execute(f"SELECT COUNT(*) FROM analytics.{mart}").fetchone()[0]
        gold_exports[mart] = {"rows": int(cnt), "file": str(out_path.relative_to(PATHS.root))}
    con.close()

    return {"dbt_status": "PASSED", "gold_marts": gold_exports}


def run_lakehouse_pipeline() -> dict[str, Any]:
    silver_summary = build_silver_tables()
    dbt_summary = run_dbt_medallion()
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "silver": silver_summary,
        "gold": dbt_summary,
    }
    report_path = PATHS.reports_dir / "lakehouse_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]Lakehouse report saved -> {report_path}[/green]")
    return report


if __name__ == "__main__":
    run_lakehouse_pipeline()
