from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, List

from .base import BaseScraper
from .trafilatura_scraper import TrafilaturaScraper


class FeedTrafilaturaScraper(BaseScraper):
	"""Parse RSS/Atom feed URLs and extract full text from feed entries."""

	def __init__(self) -> None:
		self._article_scraper = TrafilaturaScraper()

	def scrape_url(self, url: str, **kwargs: Any) -> Dict[str, Any] | None:
		"""Scrape one feed URL and return extracted article payloads."""
		feedparser = import_module("feedparser")
		entry_limit: int = int(kwargs.get("feed_entry_limit", 5))

		parsed = feedparser.parse(url)
		if getattr(parsed, "bozo", False) and not getattr(parsed, "entries", None):
			bozo_error = str(getattr(parsed, "bozo_exception", "feed_parse_failed"))
			return {
				"feed_url": url,
				"feed_title": None,
				"articles": [],
				"source": "feedparser+trafilatura",
				"scrape_success": False,
				"error": bozo_error,
			}

		entries = list(getattr(parsed, "entries", []))[:entry_limit]
		articles: List[Dict[str, Any]] = []
		for entry in entries:
			entry_link = entry.get("link")
			if not entry_link:
				continue

			article_payload = self._article_scraper.scrape_url(entry_link, **kwargs)
			if article_payload is None:
				continue

			article_payload["feed_entry_title"] = entry.get("title")
			article_payload["feed_entry_published"] = (
				entry.get("published") or entry.get("updated")
			)
			articles.append(article_payload)

		success_count = sum(1 for article in articles if article.get("scrape_success"))
		return {
			"feed_url": url,
			"feed_title": getattr(parsed, "feed", {}).get("title"),
			"articles": articles,
			"total_entries_seen": len(entries),
			"successful_articles": success_count,
			"source": "feedparser+trafilatura",
			"scrape_success": success_count > 0,
			"error": None if success_count > 0 else "no_article_extracted",
		}
