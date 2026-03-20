from __future__ import annotations

from typing import Any, Dict

from src.config import get_app_settings
from src.scraper.news_feed_scraper import NewsFeedScraper
from src.scraper.links import ALL_LINKS
from src.formatter.formatter import ArticleFormatter
from src.db.db_insert import save_feed


def _process_feed(raw_feed: Dict[str, Any]) -> Dict[str, Any]:
	"""Format and translate a single feed result."""
	return ArticleFormatter([raw_feed]).run()[0]


def main() -> None:
	settings = get_app_settings()
	scraper = NewsFeedScraper(
		urls=ALL_LINKS,
		max_workers=settings.scraper_max_workers,
		article_workers=max(2, min(6, settings.scraper_max_workers)),
	)

	def on_result(raw_feed: Dict[str, Any]) -> None:
		formatted_feed = _process_feed(raw_feed)
		stats = save_feed(formatted_feed)
		print(f"[db] {formatted_feed['feed_title']} — {stats}")

	scraper.run(on_result=on_result)