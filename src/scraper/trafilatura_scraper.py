from __future__ import annotations

import json
from importlib import import_module
from typing import Any, Dict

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


class TrafilaturaScraper(BaseScraper):
	"""Concrete scraper that extracts article content with trafilatura."""

	def scrape_url(self, url: str, **kwargs: Any) -> Dict[str, Any] | None:
		"""Download and extract structured article data from a URL.

		The scraper tries trafilatura's fetcher first and falls back to httpx.
		"""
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
						"source": "trafilatura",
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
				"source": "trafilatura",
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
			"source": "trafilatura",
			"scrape_success": False,
			"error": message,
		}
