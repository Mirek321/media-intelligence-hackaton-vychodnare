from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict

from src.config import get_app_settings
from src.scraper.news_feed_scraper import NewsFeedScraper
from src.scraper.links import ALL_LINKS
from src.formatter.formatter import format_one_feed
from src.db.db_insert import save_feed
from src.analyzer.pipeline import create_pipeline, enrich_articles


def _process_feed(raw_feed: Dict[str, Any]) -> Dict[str, Any]:
    """Format and translate a single feed result."""
    return format_one_feed(raw_feed)


def _process_and_save_feed(raw_feed: Dict[str, Any]) -> None:
    """Format, translate, and save a feed (runs in formatter thread pool)."""
    try:
        formatted_feed = _process_feed(raw_feed)
        stats = save_feed(formatted_feed)
        print(f"[db] {formatted_feed['feed_title']} — {stats}")
    except Exception as e:
        print(f"[error] Failed to process feed: {e}", flush=True)


def main() -> None:
    """Main scraping pipeline entry point."""
    settings = get_app_settings()

    # Load models before scraping starts so there's no cold-start delay
    print("[pipeline] Loading analyzer models...")
    pipeline = create_pipeline()

    scraper = NewsFeedScraper(
        urls=ALL_LINKS,
        max_workers=settings.scraper_max_workers,
        article_workers=max(2, min(6, settings.scraper_max_workers)),
    )

    with ThreadPoolExecutor(max_workers=2) as formatter_executor:
        futures = []

        def on_result(raw_feed: Dict[str, Any]) -> None:
            """Queue the feed for formatting instead of blocking."""
            future = formatter_executor.submit(_process_and_save_feed, raw_feed)
            futures.append(future)

        scraper.run(on_result=on_result)

        for future in futures:
            future.result()

    print("[pipeline] Scraping done — starting enrichment...")
    count = asyncio.run(enrich_articles(pipeline))
    print(f"[pipeline] Done — {count} articles enriched")


def run_scraping_pipeline() -> None:
    """Backward-compatible alias for the pipeline entrypoint."""
    main()