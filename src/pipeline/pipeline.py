from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.config import get_settings
from src.scraper.news_feed_scraper import NewsFeedScraper
from src.scraper.links import ALL_LINKS
from src.formatter.formatter import ArticleFormatter

OUTPUT_FILE = Path("data/articles.json")


def _process_feed(raw_feed: Dict[str, Any]) -> Dict[str, Any]:
	"""Format and translate a single feed result."""
	return ArticleFormatter([raw_feed]).run()[0]


def main() -> None:
	settings = get_settings()
	scraper = NewsFeedScraper(
		urls=ALL_LINKS,
		max_workers=settings.scraper_max_workers,
		article_workers=max(2, min(6, settings.scraper_max_workers)),
	)

	#first = True
	#debug_file = OUTPUT_FILE.open("w", encoding="utf-8")
	#debug_file.write("[\n")

	def on_result(raw_feed: Dict[str, Any]) -> None:
		#nonlocal first
		formatted_feed = _process_feed(raw_feed)

		# stream to debug JSON
		#if not first:
		#	debug_file.write(",\n")
		#debug_file.write(json.dumps(formatted_feed, ensure_ascii=False, indent=2))
		#debug_file.flush()
		#first = False

		# fill database
		# db.insert(formatted_feed)

	try:
		scraper.run(on_result=on_result)
	#finally:
	#	debug_file.write("\n]")
	#	debug_file.close()