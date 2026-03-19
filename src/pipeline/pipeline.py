from __future__ import annotations

from typing import Any, Dict, Sequence

from src.config import get_settings
from src.scraper.base import UrlGroup
from src.scraper.factory import create_scraper
from src.scraper.links import ALL_LINKS


def run_scraping_pipeline(
	urls: Sequence[UrlGroup] | None = None,
) -> list[Dict[str, Any]]:
	"""Run scraping with strategy and concurrency from app settings."""
	settings = get_settings()
	scraper = create_scraper(settings.scraper_strategy)
	target_urls = urls if urls is not None else ALL_LINKS
	return scraper.run(target_urls, max_workers=settings.scraper_max_workers)
