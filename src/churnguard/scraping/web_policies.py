"""Robots.txt-respecting live web scraper for official Indonesian bank FAQ & product pages."""

from __future__ import annotations

import hashlib
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura
from bs4 import BeautifulSoup

USER_AGENT = "ChurnGuardLabResearch/2.0 (+https://github.com/DKhrisadi/bank-churn-analytics)"


def _check_robots(client: httpx.Client, url: str) -> tuple[bool, str]:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    try:
        r = client.get(robots_url, timeout=8.0)
        if r.status_code == 200:
            rp.parse(r.text.splitlines())
            allowed = rp.can_fetch(USER_AGENT, url) and rp.can_fetch("*", url)
            return allowed, "robots_parsed"
        if r.status_code in (404, 410):
            return True, f"no_robots_http_{r.status_code}"
        return False, f"robots_blocked_http_{r.status_code}"
    except Exception as exc:
        return False, f"robots_error_{type(exc).__name__}"


def _extract_clean_text(html: str, url: str) -> tuple[str, str]:
    """Extract clean article/FAQ text via Trafilatura with BeautifulSoup fallback."""
    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.string.strip() if soup.title and soup.title.string else url)
    extracted = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
    )
    if extracted and len(extracted.strip()) >= 200:
        return title, extracted.strip()

    for tag in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
        tag.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    return title, text.strip()


def scrape_bank_policy_pages(
    banks: list[dict[str, Any]],
    raw_html_dir: Path,
    delay_seconds: float = 0.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scrape public official bank pages with strict robots.txt checks and SHA-256 hashes."""
    raw_html_dir.mkdir(parents=True, exist_ok=True)
    scraped_docs: list[dict[str, Any]] = []
    audit_log: list[dict[str, Any]] = []

    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
    with httpx.Client(timeout=15.0, headers=headers, follow_redirects=True) as client:
        for bank in banks:
            bank_id = bank["bank_id"]
            for idx, url in enumerate(bank.get("policy_urls", [])):
                scraped_at = datetime.now(UTC).isoformat()
                allowed, robots_note = _check_robots(client, url)
                if not allowed:
                    audit_log.append(
                        {
                            "bank_id": bank_id,
                            "url": url,
                            "robots_allowed": False,
                            "robots_note": robots_note,
                            "http_status": None,
                            "extracted_chars": 0,
                            "sha256": None,
                            "scraped_at_utc": scraped_at,
                        }
                    )
                    continue

                try:
                    resp = client.get(url)
                    html = resp.text
                    raw_bytes = resp.content
                    sha256 = hashlib.sha256(raw_bytes).hexdigest()

                    if resp.status_code == 200 and len(html) > 500:
                        html_path = raw_html_dir / f"{bank_id}_{idx}_{sha256[:10]}.html"
                        html_path.write_bytes(raw_bytes)
                        title, clean_text = _extract_clean_text(html, url)
                        if len(clean_text) >= 180:
                            scraped_docs.append(
                                {
                                    "doc_id": f"web_{bank_id}_{idx}_{sha256[:10]}",
                                    "bank_id": bank_id,
                                    "bank_name": bank["display_name"],
                                    "source_type": "official_web_page",
                                    "source_url": str(resp.url),
                                    "title": title[:200],
                                    "content": clean_text[:25000],
                                    "sha256": sha256,
                                    "scraped_at_utc": scraped_at,
                                }
                            )
                        audit_log.append(
                            {
                                "bank_id": bank_id,
                                "url": str(resp.url),
                                "robots_allowed": True,
                                "robots_note": robots_note,
                                "http_status": resp.status_code,
                                "extracted_chars": len(clean_text),
                                "sha256": sha256,
                                "scraped_at_utc": scraped_at,
                            }
                        )
                    else:
                        audit_log.append(
                            {
                                "bank_id": bank_id,
                                "url": url,
                                "robots_allowed": True,
                                "robots_note": robots_note,
                                "http_status": resp.status_code,
                                "extracted_chars": 0,
                                "sha256": sha256,
                                "scraped_at_utc": scraped_at,
                            }
                        )
                except Exception as exc:
                    audit_log.append(
                        {
                            "bank_id": bank_id,
                            "url": url,
                            "robots_allowed": True,
                            "robots_note": robots_note,
                            "http_status": None,
                            "error": f"{type(exc).__name__}: {exc}",
                            "extracted_chars": 0,
                            "sha256": None,
                            "scraped_at_utc": scraped_at,
                        }
                    )
                time.sleep(delay_seconds)

    return scraped_docs, audit_log
