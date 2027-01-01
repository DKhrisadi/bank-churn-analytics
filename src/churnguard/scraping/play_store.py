"""Live Google Play Store scraper for Indonesian banking apps (reviews + app metadata)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from google_play_scraper import Sort, reviews
from google_play_scraper import app as gp_app


def scrape_play_store_bank(
    bank: dict[str, Any],
    target_count: int = 2500,
    delay_seconds: float = 0.35,
    batch_size: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scrape live app metadata and paginated Indonesian reviews from Google Play Store."""
    bank_id = bank["bank_id"]
    app_id = bank["play_store_id"]
    scraped_at = datetime.now(UTC).isoformat()

    info = gp_app(app_id, lang="id", country="id")
    app_meta = {
        "bank_id": bank_id,
        "display_name": bank["display_name"],
        "institution": bank["institution"],
        "ticker": bank["ticker"],
        "segment": bank["segment"],
        "platform": "android_play_store",
        "store_app_id": app_id,
        "app_title": info.get("title"),
        "store_rating": info.get("score"),
        "ratings_count": info.get("ratings"),
        "reviews_count": info.get("reviews"),
        "histogram_1": info.get("histogram", [0, 0, 0, 0, 0])[0] if info.get("histogram") else None,
        "histogram_2": info.get("histogram", [0, 0, 0, 0, 0])[1] if info.get("histogram") else None,
        "histogram_3": info.get("histogram", [0, 0, 0, 0, 0])[2] if info.get("histogram") else None,
        "histogram_4": info.get("histogram", [0, 0, 0, 0, 0])[3] if info.get("histogram") else None,
        "histogram_5": info.get("histogram", [0, 0, 0, 0, 0])[4] if info.get("histogram") else None,
        "installs": info.get("installs"),
        "real_installs": info.get("realInstalls"),
        "current_version": info.get("version"),
        "released": info.get("released"),
        "updated_epoch": info.get("updated"),
        "developer": info.get("developer"),
        "developer_email": info.get("developerEmail"),
        "developer_website": info.get("developerWebsite"),
        "description": info.get("description"),
        "recent_changes": info.get("recentChanges"),
        "scraped_at_utc": scraped_at,
    }

    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    continuation_token = None
    attempts = 0
    max_attempts = (target_count // batch_size) + 12

    while len(collected) < target_count and attempts < max_attempts:
        attempts += 1
        remaining = target_count - len(collected)
        req_count = min(batch_size, remaining)

        try:
            batch, continuation_token = reviews(
                app_id,
                lang="id",
                country="id",
                sort=Sort.NEWEST,
                count=req_count,
                continuation_token=continuation_token,
            )
        except Exception:
            time.sleep(min(2.0 * attempts, 5.0))
            if attempts >= max_attempts:
                break
            continue

        if not batch:
            break

        for r in batch:
            rid = str(r.get("reviewId", ""))
            if not rid or rid in seen_ids:
                continue
            seen_ids.add(rid)
            at_val = r.get("at")
            replied_val = r.get("repliedAt")
            collected.append(
                {
                    "review_id": rid,
                    "bank_id": bank_id,
                    "platform": "android_play_store",
                    "store_app_id": app_id,
                    "user_name_raw": r.get("userName"),
                    "content": r.get("content") or "",
                    "score": int(r["score"]) if r.get("score") is not None else None,
                    "thumbs_up_count": int(r.get("thumbsUpCount") or 0),
                    "app_version": r.get("reviewCreatedVersion") or r.get("appVersion"),
                    "reviewed_at": at_val.isoformat() if hasattr(at_val, "isoformat") else str(at_val),
                    "reply_content": r.get("replyContent"),
                    "replied_at": (
                        replied_val.isoformat()
                        if hasattr(replied_val, "isoformat")
                        else (str(replied_val) if replied_val else None)
                    ),
                    "scraped_at_utc": scraped_at,
                }
            )

        if continuation_token is None:
            break
        time.sleep(delay_seconds)

    return app_meta, collected
