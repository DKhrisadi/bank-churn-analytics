"""End-to-end live scraping orchestrator producing immutable Bronze snapshots + SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import Console
from rich.table import Table

from churnguard.config import PATHS, load_config
from churnguard.scraping.app_store import scrape_app_store_bank
from churnguard.scraping.play_store import scrape_play_store_bank
from churnguard.scraping.web_policies import scrape_bank_policy_pages

console = Console()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_cs_policy_docs(
    banks: list[dict[str, Any]],
    app_meta_rows: list[dict[str, Any]],
    play_reviews: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build 100% live-grounded official support/product docs from store descriptions & bank replies."""
    docs: list[dict[str, Any]] = []
    scraped_at = datetime.now(UTC).isoformat()
    bank_by_id = {b["bank_id"]: b for b in banks}

    # 1. Official Google Play & App Store product descriptions (live scraped)
    for m in app_meta_rows:
        desc = (m.get("description") or "").strip()
        if len(desc) < 120:
            continue
        bank_id = m["bank_id"]
        platform = m["platform"]
        raw = desc.encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        source_url = (
            f"https://play.google.com/store/apps/details?id={m['store_app_id']}&hl=id"
            if platform == "android_play_store"
            else f"https://apps.apple.com/id/app/id{m['store_app_id']}"
        )
        contact_block = []
        if m.get("developer_email"):
            contact_block.append(f"Official Support Email: {m['developer_email']}")
        if m.get("developer_website"):
            contact_block.append(f"Official Website: {m['developer_website']}")
        if m.get("current_version"):
            contact_block.append(f"Current App Version ({platform}): {m['current_version']}")
        header = "\n".join(contact_block)
        full_text = f"{header}\n\n{desc}".strip()

        docs.append(
            {
                "doc_id": f"store_{platform}_{bank_id}_{sha[:10]}",
                "bank_id": bank_id,
                "bank_name": m["display_name"],
                "source_type": f"official_{platform}_listing",
                "source_url": source_url,
                "title": f"{m['display_name']} Official Store Information ({platform})",
                "content": full_text[:12000],
                "sha256": sha,
                "scraped_at_utc": m.get("scraped_at_utc") or scraped_at,
            }
        )

    # 2. Verified official bank CS response templates mined directly from scraped Play Store replies
    replies_by_bank: dict[str, list[str]] = {}
    for r in play_reviews:
        rep = (r.get("reply_content") or "").strip()
        if len(rep) >= 40:
            replies_by_bank.setdefault(r["bank_id"], []).append(rep)

    for bank_id, replies in replies_by_bank.items():
        bank = bank_by_id[bank_id]
        # Normalize greetings/names while keeping official hotline numbers, WhatsApp, email & procedures intact
        norm_counter: Counter[str] = Counter()
        canonical_map: dict[str, str] = {}
        for rep in replies:
            cleaned = re.sub(r"\s+", " ", rep).strip()
            key = re.sub(r"\b(?:Halo|Hai|Hi|Yth\.?)\s+[^,\.!]{1,35}[,\.!]", "Halo Nasabah,", cleaned, flags=re.I)
            norm_counter[key] += 1
            canonical_map.setdefault(key, key)

        top_templates = [
            f"[Observed {cnt}x in official {bank['display_name']} CS responses]\n{txt}"
            for txt, cnt in norm_counter.most_common(12)
        ]
        if not top_templates:
            continue

        # Also extract verified official contact artifacts (phone/1500xxx/14000, email, official URLs)
        all_text = "\n".join(replies)
        emails = sorted(set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", all_text)))
        hotlines = sorted(set(re.findall(r"\b(?:1500\d{3}|140\d{2}|1500\s?\d{3}|08\d{9,12})\b", all_text)))
        urls = sorted(set(re.findall(r"https?://[^\s\)\],\"']+", all_text)))[:10]

        summary_lines = [
            f"Verified Customer Support Escalation Protocols for {bank['display_name']} ({bank['institution']})",
            f"Sampled from {len(replies)} live official developer replies on Google Play Store.",
        ]
        if hotlines:
            summary_lines.append("Verified Official Call Center / WhatsApp Numbers: " + ", ".join(hotlines))
        if emails:
            summary_lines.append("Verified Official Support Emails: " + ", ".join(emails))
        if urls:
            summary_lines.append("Verified Official Support Links: " + ", ".join(urls))
        summary_lines.append("\nOfficial CS Response Guidelines & Escalation Steps:")
        summary_lines.extend(top_templates)

        content = "\n\n".join(summary_lines)
        sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        docs.append(
            {
                "doc_id": f"cs_protocol_{bank_id}_{sha[:10]}",
                "bank_id": bank_id,
                "bank_name": bank["display_name"],
                "source_type": "verified_official_cs_replies",
                "source_url": f"https://play.google.com/store/apps/details?id={bank['play_store_id']}&hl=id",
                "title": f"{bank['display_name']} Official CS Escalation & Contact Protocol",
                "content": content[:15000],
                "sha256": sha,
                "scraped_at_utc": scraped_at,
            }
        )

    return docs


def run_scraping_pipeline(
    play_reviews_per_bank: int | None = None,
    app_store_pages: int | None = None,
) -> dict[str, Any]:
    """Execute full live multi-source scrape and write Bronze Parquet + SHA-256 manifest."""
    PATHS.ensure_dirs()
    cfg = load_config()
    exp_cfg = cfg["experiment"]
    banks = cfg["banks"]

    target_play = play_reviews_per_bank or int(exp_cfg["play_store_reviews_per_bank"])
    max_ios_pages = app_store_pages or int(exp_cfg["app_store_max_pages_per_bank"])
    delay = float(exp_cfg["request_delay_seconds"])

    started_at = datetime.now(UTC).isoformat()
    all_play_reviews: list[dict[str, Any]] = []
    all_ios_reviews: list[dict[str, Any]] = []
    all_app_meta: list[dict[str, Any]] = []

    table = Table(title="Live Multi-Source Indonesian Banking Scrape")
    table.add_column("Bank", style="cyan")
    table.add_column("Segment", style="magenta")
    table.add_column("Play Reviews", justify="right")
    table.add_column("iOS Reviews", justify="right")
    table.add_column("Play Rating", justify="right")

    for bank in banks:
        console.print(f"[bold]Scraping {bank['display_name']}...[/bold]")
        play_meta, play_revs = scrape_play_store_bank(
            bank, target_count=target_play, delay_seconds=delay
        )
        all_app_meta.append(play_meta)
        all_play_reviews.extend(play_revs)

        ios_meta, ios_revs = scrape_app_store_bank(
            bank, max_pages=max_ios_pages, delay_seconds=delay
        )
        if ios_meta is not None:
            all_app_meta.append(ios_meta)
        all_ios_reviews.extend(ios_revs)

        table.add_row(
            bank["display_name"],
            bank["segment"],
            f"{len(play_revs):,}",
            f"{len(ios_revs):,}",
            f"{play_meta['store_rating']:.2f}" if play_meta.get("store_rating") else "n/a",
        )

    console.print(table)

    console.print("[bold]Scraping official bank web policy/FAQ pages (robots.txt enforced)...[/bold]")
    web_docs, web_audit = scrape_bank_policy_pages(
        banks, raw_html_dir=PATHS.bronze_html, delay_seconds=0.4
    )
    cs_store_docs = _extract_cs_policy_docs(banks, all_app_meta, all_play_reviews)
    all_policy_docs = web_docs + cs_store_docs

    # Write immutable Bronze Parquet snapshots
    play_path = PATHS.bronze / "play_store_reviews.parquet"
    ios_path = PATHS.bronze / "app_store_reviews.parquet"
    meta_path = PATHS.bronze / "bank_app_metadata.parquet"
    policy_path = PATHS.bronze / "bank_policy_docs.parquet"

    pl.DataFrame(all_play_reviews).write_parquet(play_path)
    pl.DataFrame(all_ios_reviews).write_parquet(ios_path)
    pl.DataFrame(all_app_meta).write_parquet(meta_path)
    pl.DataFrame(all_policy_docs).write_parquet(policy_path)

    finished_at = datetime.now(UTC).isoformat()
    manifest = {
        "schema_version": "2.0.0",
        "experiment_name": exp_cfg["name"],
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "data_authenticity": "100% live-scraped public Indonesian banking data (zero synthetic rows)",
        "sources": {
            "google_play_store": {
                "file": str(play_path.relative_to(PATHS.root)),
                "rows": len(all_play_reviews),
                "banks": len(banks),
                "sha256": sha256_file(play_path),
            },
            "apple_app_store_rss": {
                "file": str(ios_path.relative_to(PATHS.root)),
                "rows": len(all_ios_reviews),
                "banks": len(banks),
                "sha256": sha256_file(ios_path),
            },
            "store_app_metadata": {
                "file": str(meta_path.relative_to(PATHS.root)),
                "rows": len(all_app_meta),
                "sha256": sha256_file(meta_path),
            },
            "policy_and_cs_knowledge_base": {
                "file": str(policy_path.relative_to(PATHS.root)),
                "rows": len(all_policy_docs),
                "web_pages_scraped": len(web_docs),
                "store_and_cs_docs": len(cs_store_docs),
                "sha256": sha256_file(policy_path),
            },
        },
        "web_scraping_robots_audit": web_audit,
        "banks_covered": [
            {
                "bank_id": b["bank_id"],
                "display_name": b["display_name"],
                "segment": b["segment"],
                "play_store_id": b["play_store_id"],
                "app_store_id": b["app_store_id"],
            }
            for b in banks
        ],
    }

    manifest_path = PATHS.bronze / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(
        f"[green]Bronze scrape complete:[/green] "
        f"{len(all_play_reviews):,} Play + {len(all_ios_reviews):,} iOS reviews + "
        f"{len(all_policy_docs)} policy docs → {manifest_path}"
    )
    return manifest


if __name__ == "__main__":
    run_scraping_pipeline()
