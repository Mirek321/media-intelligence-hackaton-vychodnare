from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from importlib import import_module
from typing import Any, Dict, List

import httpx

from .base import BaseScraper


DEFAULT_HEADERS: dict[str, str] = {
	"User-Agent": (
		"Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
		"AppleWebKit/537.36 (KHTML, like Gecko) "
		"Chrome/123.0.0.0 Safari/537.36"
	),
	"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
	"Accept-Language": "en-US,en;q=0.9",
}


class NewsFeedScraper(BaseScraper):
	"""Scrape RSS/Atom feeds and extract full text from linked articles."""

	def scrape_url(self, url: str, **kwargs: Any) -> Dict[str, Any] | None:
		"""Scrape one feed URL and return extracted article payloads."""
		feedparser = import_module("feedparser")
		raw_entry_limit = kwargs.get("feed_entry_limit")
		entry_limit: int | None = int(raw_entry_limit) if raw_entry_limit is not None else None
		raw_article_workers = kwargs.get("article_workers", 4)
		article_workers: int = max(1, int(raw_article_workers))

		parsed = feedparser.parse(url)
		if getattr(parsed, "bozo", False) and not getattr(parsed, "entries", None):
			bozo_error = str(getattr(parsed, "bozo_exception", "feed_parse_failed"))
			return {
				"feed_url": url,
				"feed_title": None,
				"articles": [],
				"source": "feed+trafilatura",
				"scrape_success": False,
				"error": bozo_error,
			}

		entries = list(getattr(parsed, "entries", []))
		if entry_limit is not None:
			entries = entries[:entry_limit]
		entry_payloads: list[dict[str, str | None]] = []
		for entry in entries:
			entry_link = entry.get("link")
			if not entry_link:
				continue
			entry_payloads.append(
				{
					"link": entry_link,
					"title": entry.get("title"),
					"published": entry.get("published") or entry.get("updated"),
				}
			)

		articles: List[Dict[str, Any]] = []
		with ThreadPoolExecutor(max_workers=min(article_workers, max(1, len(entry_payloads)))) as executor:
			future_to_entry: dict[Future[Dict[str, Any] | None], dict[str, str | None]] = {
				executor.submit(self._extract_article, payload["link"] or "", **kwargs): payload
				for payload in entry_payloads
			}

			for future in as_completed(future_to_entry):
				entry_payload = future_to_entry[future]
				article_payload = future.result()
				if article_payload is None:
					continue
				article_payload["feed_entry_title"] = entry_payload["title"]
				article_payload["feed_entry_published"] = entry_payload["published"]
				articles.append(article_payload)

		success_count = sum(1 for article in articles if article.get("scrape_success"))
		return {
			"feed_url": url,
			"feed_title": getattr(parsed, "feed", {}).get("title"),
			"articles": articles,
			"total_entries_seen": len(entries),
			"successful_articles": success_count,
			"scrape_success": success_count > 0,
			"error": None if success_count > 0 else "no_article_extracted",
		}

	def _extract_article(self, url: str, **kwargs: Any) -> Dict[str, Any] | None:
		"""Download and extract one article from an entry URL."""
		timeout: float = float(kwargs.get("timeout", 12.0))
		min_text_length: int = int(kwargs.get("min_text_length", 120))
		headers: dict[str, str] = dict(DEFAULT_HEADERS)
		headers.update(kwargs.get("headers", {}))

		trafilatura_module = import_module("trafilatura")
		downloader = trafilatura_module.fetch_url
		extractor = trafilatura_module.extract

		downloaded = downloader(url)
		if not downloaded:
			downloaded = self._download_with_httpx(url=url, timeout=timeout, headers=headers)

		if not downloaded:
			return self._error_payload(url=url, message="download_failed")

		extracted_json = extractor(
			downloaded,
			output_format="json",
			with_metadata=True,
			include_comments=False,
		)
		if extracted_json:
			try:
				payload = json.loads(extracted_json)
				text = payload.get("text")
				if text and len(text) >= min_text_length:
					return {
						"url": payload.get("url") or url,
						"title": payload.get("title"),
						"text": text,
						"author": payload.get("author"),
						"published_date": payload.get("date"),
						"scrape_success": True,
						"error": None,
					}
			except json.JSONDecodeError:
				pass

		fallback_text = extractor(downloaded, output_format="txt", include_comments=False)
		if fallback_text and len(fallback_text) >= min_text_length:
			return {
				"url": url,
				"title": None,
				"text": fallback_text,
				"author": None,
				"published_date": None,
				"scrape_success": True,
				"error": None,
			}

		return self._error_payload(url=url, message="extraction_failed_or_too_short")

	@staticmethod
	def _download_with_httpx(url: str, timeout: float, headers: dict[str, str]) -> str | None:
		"""Fallback downloader for sites where trafilatura.fetch_url fails."""
		try:
			with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
				response = client.get(url)
				if response.status_code == 200 and response.text:
					return response.text
		except Exception:
			return None
		return None

	@staticmethod
	def _error_payload(url: str, message: str) -> Dict[str, Any]:
		"""Return a normalized error payload for failed scrape attempts."""
		return {
			"url": url,
			"title": None,
			"text": None,
			"author": None,
			"published_date": None,
			"scrape_success": False,
			"error": message,
		}
