from __future__ import annotations

import atexit
import json
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from importlib import import_module
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Sequence

import httpx

from .base import BaseScraper, UrlGroup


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
	"""Scrape RSS/Atom feeds and extract full text from linked articles.

	All configuration is provided at construction time so that ``run()``
	takes no arguments:

	    scraper = NewsFeedScraper(
	        urls=ALL_LINKS,
	        max_workers=8,
	        article_workers=4,
	        feed_entry_limit=10,
	    )
	    results = scraper.run()
	"""

	def __init__(
		self,
		urls: Sequence[UrlGroup],
		*,
		max_workers: int = 4,
		article_workers: int = 2,
		feed_entry_limit: int | None = None,
		timeout: float = 12.0,
		min_text_length: int = 120,
		timing: bool = True,
		timing_hook: Callable[[Dict[str, Any]], Any] | None = None,
		timing_print_at_exit: bool = True,
	) -> None:
		self._urls = urls
		self._max_workers = max_workers
		self._scraper_kwargs: Dict[str, Any] = {
			"article_workers": article_workers,
			"feed_entry_limit": feed_entry_limit,
			"timeout": timeout,
			"min_text_length": min_text_length,
			"timing": timing,
			"timing_hook": timing_hook,
			"timing_print_at_exit": timing_print_at_exit,
		}

		self._feedparser = import_module("feedparser")
		self._trafilatura = import_module("trafilatura")
		self._http_client = httpx.Client(
			headers=DEFAULT_HEADERS,
			limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
			follow_redirects=True,
			timeout=timeout,
		)
		self._t0_run: float = 0.0
		self._collected_timing: list[Dict[str, Any]] = []
		self._active_timing_hook: Callable[[Dict[str, Any]], Any] | None = None

	def __del__(self) -> None:
		try:
			self._http_client.close()
		except Exception:
			pass

	# ------------------------------------------------------------------ #
	# Public entry point                                                   #
	# ------------------------------------------------------------------ #

	def run(self, on_result=None) -> list[Dict[str, Any]]:
		"""Scrape all configured feeds and return aggregated results."""
		return super().run(
			self._urls,
			max_workers=self._max_workers,
			on_result=on_result,
			**self._scraper_kwargs,
		)

	# ------------------------------------------------------------------ #
	# BaseScraper hooks                                                    #
	# ------------------------------------------------------------------ #

	def before_run(self, urls: list[str], **kwargs: Any) -> None:
		self._t0_run = time.perf_counter()
		self._collected_timing = []

		timing_requested = bool(kwargs.get("timing", True))
		provided_timing_hook = kwargs.get("timing_hook")

		if timing_requested:
			def _collect_timing(metric: Dict[str, Any]) -> None:
				self._collected_timing.append(metric)
				if callable(provided_timing_hook):
					provided_timing_hook(metric)

			# Store on self so scrape_url can read it without kwargs mutation.
			self._active_timing_hook = _collect_timing
		else:
			self._active_timing_hook = provided_timing_hook if callable(provided_timing_hook) else None

	def after_run(self, results: List[Dict[str, Any]], **kwargs: Any) -> None:
		total_elapsed = time.perf_counter() - self._t0_run
		timing_requested = bool(kwargs.get("timing", True))
		timing_print_at_exit = bool(kwargs.get("timing_print_at_exit", True))

		total_feeds = len(results)
		total_entries_seen = sum(int(r.get("total_entries_seen", 0)) for r in results)
		entries_seen_per_feed = [
			{"feed_url": r.get("feed_url"), "entries_seen": int(r.get("total_entries_seen", 0))}
			for r in results
		]
		total_articles = sum(len(r.get("articles", [])) for r in results)
		total_successful_feeds = sum(1 for r in results if r.get("scrape_success"))
		total_successful_articles = sum(int(r.get("successful_articles", 0)) for r in results)

		log_lines: list[str] = []

		if timing_requested:
			for metric in self._collected_timing:
				log_lines.append(f"[scraper-timing] {json.dumps(metric, ensure_ascii=False)}")

		log_lines.append(
			"[pipeline-summary] "
			+ json.dumps(
				{
					"total_elapsed_seconds": round(total_elapsed, 4),
					"feeds_total": total_feeds,
					"feeds_successful": total_successful_feeds,
					"entries_seen_total_all_feeds": total_entries_seen,
					"entries_seen_per_feed": entries_seen_per_feed,
					"articles_total": total_articles,
					"articles_successful": total_successful_articles,
					"article_workers": kwargs.get("article_workers"),
				},
				ensure_ascii=False,
			)
		)

		if timing_print_at_exit:
			def _emit_logs_at_exit(lines: list[str]) -> None:
				print("")
				for line in lines:
					print(line)

			atexit.register(_emit_logs_at_exit, log_lines)
		else:
			for line in log_lines:
				print(line)

	# ------------------------------------------------------------------ #
	# Core scraping                                                        #
	# ------------------------------------------------------------------ #

	def scrape_url(self, url: str, **kwargs: Any) -> Dict[str, Any] | None:
		"""Scrape one feed URL and return extracted article payloads."""
		t0_total = time.perf_counter()

		# Use the timing hook stored by before_run rather than kwargs,
		# since before_run cannot mutate the caller's kwargs dict.
		timing_hook = self._active_timing_hook
		timing_enabled = False  # per-feed console print suppressed; hook collects instead

		raw_entry_limit = kwargs.get("feed_entry_limit")
		entry_limit: int | None = int(raw_entry_limit) if raw_entry_limit is not None else None
		article_workers: int = max(1, int(kwargs.get("article_workers", 2)))

		t0_parse = time.perf_counter()
		parsed = self._feedparser.parse(url)
		parse_seconds = time.perf_counter() - t0_parse

		if getattr(parsed, "bozo", False) and not getattr(parsed, "entries", None):
			bozo_error = str(getattr(parsed, "bozo_exception", "feed_parse_failed"))
			self._emit_timing(
				enabled=timing_enabled,
				hook=timing_hook,
				metrics={
					"feed_url": url,
					"parse_seconds": round(parse_seconds, 4),
					"extract_seconds": 0.0,
					"total_seconds": round(time.perf_counter() - t0_total, 4),
					"entry_count": 0,
					"entry_link_count": 0,
					"article_success_count": 0,
					"article_workers": article_workers,
					"bozo": True,
					"error": bozo_error,
				},
			)
			return {
				"feed_url": url,
				"feed_title": None,
				"articles": [],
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
		article_durations: list[float] = []
		t0_extract = time.perf_counter()

		if article_workers == 1:
			for payload in entry_payloads:
				article_payload, elapsed = self._extract_article_timed(payload["link"] or "", **kwargs)
				article_durations.append(elapsed)
				if article_payload is not None:
					articles.append(article_payload)
		else:
			with ThreadPoolExecutor(max_workers=min(article_workers, max(1, len(entry_payloads)))) as executor:
				future_to_entry: dict[Future[tuple[Dict[str, Any] | None, float]], dict[str, str | None]] = {
					executor.submit(self._extract_article_timed, payload["link"] or "", **kwargs): payload
					for payload in entry_payloads
				}
				for future in as_completed(future_to_entry):
					article_payload, elapsed = future.result()
					article_durations.append(elapsed)
					if article_payload is not None:
						articles.append(article_payload)

		extract_seconds = time.perf_counter() - t0_extract
		success_count = sum(1 for article in articles if article.get("scrape_success"))
		avg_article_seconds = (
			sum(article_durations) / len(article_durations) if article_durations else 0.0
		)

		self._emit_timing(
			enabled=timing_enabled,
			hook=timing_hook,
			metrics={
				"feed_url": url,
				"parse_seconds": round(parse_seconds, 4),
				"extract_seconds": round(extract_seconds, 4),
				"total_seconds": round(time.perf_counter() - t0_total, 4),
				"entry_count": len(entries),
				"entry_link_count": len(entry_payloads),
				"article_success_count": success_count,
				"article_workers": article_workers,
				"avg_article_seconds": round(avg_article_seconds, 4),
				"bozo": bool(getattr(parsed, "bozo", False)),
				"error": None,
			},
		)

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

		downloader = self._trafilatura.fetch_url
		extractor = self._trafilatura.extract
		bare_extraction = getattr(self._trafilatura, "bare_extraction", None)

		downloaded = self._download_with_httpx(
			url=url,
			timeout=timeout,
			headers=headers,
			client=self._http_client,
		)
		if not downloaded:
			downloaded = downloader(url)

		if not downloaded:
			return self._error_payload(url=url, message="download_failed")

		if callable(bare_extraction):
			payload = bare_extraction(downloaded, with_metadata=True, include_comments=False)
			if payload:
				text = self._payload_get(payload, "text")
				if text and len(text) >= min_text_length:
					return {
						"url": self._payload_get(payload, "url") or url,
						"title": self._payload_get(payload, "title"),
						"text": text,
						"author": self._payload_get(payload, "author"),
						"published_date": self._payload_get(payload, "date"),
						"scrape_success": True,
						"error": None,
					}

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

	def _extract_article_timed(self, url: str, **kwargs: Any) -> tuple[Dict[str, Any] | None, float]:
		"""Run article extraction and return (payload, elapsed_seconds)."""
		t0 = time.perf_counter()
		payload = self._extract_article(url, **kwargs)
		return payload, time.perf_counter() - t0

	@staticmethod
	def _download_with_httpx(
		url: str,
		timeout: float,
		headers: dict[str, str],
		client: httpx.Client | None = None,
	) -> str | None:
		"""Fallback downloader for sites where trafilatura.fetch_url fails."""
		try:
			request_client = client
			if request_client is None:
				with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as temp_client:
					response = temp_client.get(url)
					if response.status_code == 200 and response.text:
						return response.text
			else:
				response = request_client.get(url, headers=headers, timeout=timeout)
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

	@staticmethod
	def _payload_get(payload: Any, key: str) -> Any:
		"""Read a field from either mapping-like or object-like extraction payloads."""
		if isinstance(payload, Mapping):
			return payload.get(key)
		return getattr(payload, key, None)

	@staticmethod
	def _emit_timing(
		enabled: bool,
		hook: Callable[[Dict[str, Any]], Any] | None,
		metrics: Dict[str, Any],
	) -> None:
		"""Emit timing metrics outside returned data payloads."""
		if hook is not None:
			hook(metrics)
		if enabled:
			print(f"[scraper-timing] {json.dumps(metrics, ensure_ascii=False)}")