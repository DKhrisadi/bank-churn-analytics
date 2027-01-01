"""Live Apple App Store RSS (JSON + Atom XML fallback) & iTunes Lookup API scraper."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any

import httpx

USER_AGENT = "ChurnGuardLabResearch/2.0 (+https://github.com/DKhrisadi/bank-churn-analytics)"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "im": "http://itunes.apple.com/rss"}


def _parse_xml_entries(xml_text: str, app_id: str, bank_id: str, scraped_at: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    root = ET.fromstring(xml_text)
    for entry in root.findall("atom:entry", ATOM_NS):
        rid = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        if not rid:
            continue
        title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
        body = (entry.findtext("atom:content", default="", namespaces=ATOM_NS) or "").strip()
        full_text = f"{title}. {body}".strip(". ") if title and title not in body else body
        rating_str = entry.findtext("im:rating", default="", namespaces=ATOM_NS)
        version = entry.findtext("im:version", default="", namespaces=ATOM_NS) or None
        vote_sum = entry.findtext("im:voteSum", default="0", namespaces=ATOM_NS)
        author = entry.findtext("atom:author/atom:name", default="", namespaces=ATOM_NS) or None
        updated = entry.findtext("atom:updated", default="", namespaces=ATOM_NS) or None
        rows.append(
            {
                "review_id": f"ios_{app_id}_{rid}",
                "bank_id": bank_id,
                "platform": "ios_app_store",
                "store_app_id": app_id,
                "user_name_raw": author,
                "content": full_text,
                "score": int(rating_str) if rating_str and rating_str.isdigit() else None,
                "thumbs_up_count": int(vote_sum) if vote_sum and vote_sum.isdigit() else 0,
                "app_version": version,
                "reviewed_at": updated,
                "reply_content": None,
                "replied_at": None,
                "scraped_at_utc": scraped_at,
            }
        )
    return rows


def scrape_app_store_bank(
    bank: dict[str, Any],
    max_pages: int = 10,
    delay_seconds: float = 0.6,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Fetch iTunes Lookup metadata and Indonesian iOS customer reviews with XML fallback."""
    bank_id = bank["bank_id"]
    app_id = str(bank["app_store_id"])
    scraped_at = datetime.now(UTC).isoformat()
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

    app_meta: dict[str, Any] | None = None
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with httpx.Client(timeout=15.0, headers=headers, follow_redirects=True) as client:
        # 1. iTunes Lookup metadata
        try:
            resp = client.get(f"https://itunes.apple.com/lookup?id={app_id}&country=id")
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("results"):
                    info = payload["results"][0]
                    app_meta = {
                        "bank_id": bank_id,
                        "display_name": bank["display_name"],
                        "institution": bank["institution"],
                        "ticker": bank["ticker"],
                        "segment": bank["segment"],
                        "platform": "ios_app_store",
                        "store_app_id": app_id,
                        "app_title": info.get("trackName"),
                        "store_rating": info.get("averageUserRating"),
                        "ratings_count": info.get("userRatingCount"),
                        "reviews_count": info.get("userRatingCount"),
                        "histogram_1": None,
                        "histogram_2": None,
                        "histogram_3": None,
                        "histogram_4": None,
                        "histogram_5": None,
                        "installs": None,
                        "real_installs": None,
                        "current_version": info.get("version"),
                        "released": info.get("releaseDate"),
                        "updated_epoch": None,
                        "developer": info.get("sellerName"),
                        "developer_email": None,
                        "developer_website": info.get("sellerUrl"),
                        "description": info.get("description"),
                        "recent_changes": info.get("releaseNotes"),
                        "scraped_at_utc": scraped_at,
                    }
        except Exception:
            app_meta = None

        # 2. RSS customer reviews (pages 1..max_pages, XML with polite retry for CDN empty cache)
        for page in range(1, max_pages + 1):
            page_rows: list[dict[str, Any]] = []
            for attempt in range(3):
                url = (
                    f"https://itunes.apple.com/id/rss/customerreviews/"
                    f"page={page}/id={app_id}/sortby=mostrecent/xml"
                )
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and "<entry>" in resp.text:
                        page_rows = _parse_xml_entries(resp.text, app_id, bank_id, scraped_at)
                        break
                except Exception:
                    pass
                time.sleep(0.8 * (attempt + 1))

            if not page_rows:
                break

            added = 0
            for r in page_rows:
                if r["review_id"] not in seen_ids:
                    seen_ids.add(r["review_id"])
                    collected.append(r)
                    added += 1
            if added == 0:
                break
            time.sleep(delay_seconds)

    return app_meta, collected
