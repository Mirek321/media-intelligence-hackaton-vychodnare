from __future__ import annotations

from typing import Any, Dict, List, Sequence

from src.config import get_settings
from src.scraper.news_feed_scraper import NewsFeedScraper
from src.scraper.base import UrlGroup
from src.scraper.links import ALL_LINKS


def run_scraping_pipeline(
	urls: Sequence[UrlGroup] | None = None,
	**scraper_kwargs: Any,
) -> list[Dict[str, Any]]:
	"""Run scraping with feed-based scraper and configured concurrency."""
	settings = get_settings()
	scraper = NewsFeedScraper()
	target_urls: Sequence[Dict[str, str] | list[str]] | List[Dict[str, str]] = urls if urls is not None else ALL_LINKS
	return scraper.run(
		target_urls,
		max_workers=settings.scraper_max_workers,
		**scraper_kwargs,
	)
