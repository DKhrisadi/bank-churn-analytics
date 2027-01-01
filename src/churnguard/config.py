"""Central configuration and path management for ChurnGuard Lab v2."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "banks.yaml"


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data: Path = PROJECT_ROOT / "data"
    bronze: Path = PROJECT_ROOT / "data" / "bronze"
    bronze_html: Path = PROJECT_ROOT / "data" / "bronze" / "web_html"
    silver: Path = PROJECT_ROOT / "data" / "silver"
    gold: Path = PROJECT_ROOT / "data" / "gold"
    duckdb_path: Path = PROJECT_ROOT / "data" / "lakehouse.duckdb"
    lancedb_dir: Path = PROJECT_ROOT / "data" / "lancedb"
    artifacts: Path = PROJECT_ROOT / "artifacts"
    models_dir: Path = PROJECT_ROOT / "artifacts" / "models"
    embeddings_dir: Path = PROJECT_ROOT / "artifacts" / "embeddings"
    reports_dir: Path = PROJECT_ROOT / "artifacts" / "reports"
    dbt_dir: Path = PROJECT_ROOT / "dbt"
    web_data_dir: Path = PROJECT_ROOT / "web" / "src" / "data"

    def ensure_dirs(self) -> None:
        for p in [
            self.bronze,
            self.bronze_html,
            self.silver,
            self.gold,
            self.lancedb_dir,
            self.models_dir,
            self.embeddings_dir,
            self.reports_dir,
            self.web_data_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_pii_salt() -> str:
    return os.environ.get("CHURNGUARD_PII_SALT", "churnguard-lab-2026-deterministic-salt")
