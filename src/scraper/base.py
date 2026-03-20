from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Iterable, List, Sequence


UrlGroup = dict[str, str] | list[str]


class BaseScraper(ABC):
	"""Base strategy class for web scraping implementations.

	Subclasses implement ``scrape_url`` and can optionally override hooks.
	"""

	def run(
		self,
		urls: Sequence[UrlGroup],
		*,
		max_workers: int | None = None,
		on_result: Callable[[Dict[str, Any]], None] | None = None,
		**kwargs: Any,
	) -> List[Dict[str, Any]]:
		"""Run the scraper over nested URL groups and collect results.

		URLs are processed in parallel using a thread pool. If ``on_result``
		is provided it is called with each feed result as it completes,
		allowing callers to process or persist results without buffering
		the entire dataset in memory.
		"""
		flattened_urls: List[str] = self._flatten_urls(urls)
		self.before_run(flattened_urls, **kwargs)

		results: List[Dict[str, Any]] = []
		with ThreadPoolExecutor(max_workers=max_workers) as executor:
			future_to_url: dict[Future[Dict[str, Any] | None], str] = {
				executor.submit(self.scrape_url, url, **kwargs): url
				for url in flattened_urls
			}

			for future in as_completed(future_to_url):
				url: str = future_to_url[future]
				try:
					result: Dict[str, Any] | None = future.result()
					if result is not None:
						if on_result is not None:
							on_result(result)
						results.append(result)
				except Exception as exc:
					if not self.on_error(url, exc, **kwargs):
						for pending in future_to_url:
							pending.cancel()
						raise

		self.after_run(results, **kwargs)
		return results

	@abstractmethod
	def scrape_url(self, url: str, **kwargs: Any) -> Dict[str, Any] | None:
		"""Scrape one URL and return normalized data or ``None`` to skip."""

	def before_run(self, urls: list[str], **kwargs: Any) -> None:
		"""Hook called before scraping starts."""

	def after_run(self, results: List[Dict[str, Any]], **kwargs: Any) -> None:
		"""Hook called after scraping completes."""

	def on_error(self, url: str, error: Exception, **kwargs: Any) -> bool:
		"""Handle scraping errors.

		Return ``True`` to continue after an error, or ``False`` to re-raise.
		"""
		return False

	def __call__(
		self,
		urls: Sequence[UrlGroup],
		*,
		max_workers: int | None = None,
		**kwargs: Any,
	) -> List[Dict[str, Any]]:
		"""Allow scraper instances to be used as callables."""
		return self.run(urls=urls, max_workers=max_workers, **kwargs)

	@staticmethod
	def _flatten_urls(urls: Sequence[UrlGroup]) -> list[str]:
		"""Flatten URL groups while preserving order.

		Accepts groups as either ``dict[source_name, url]``, ``list[url]``,
		or metadata dicts containing a ``link`` key.
		"""
		flattened: list[str] = []
		for group in urls:
			if isinstance(group, str):
				raise TypeError("Expected URL group, got a plain string value.")
			if isinstance(group, dict):
				# New format: {"country": "DE", "name": "...", "link": "..."}
				link_value = group.get("link")
				if isinstance(link_value, str):
					flattened.append(link_value)
					continue

				# Backward-compatible format: {"source_name": "https://..."}
				flattened.extend(BaseScraper._ensure_str_urls(group.values()))
				continue
			if isinstance(group, list):
				flattened.extend(BaseScraper._ensure_str_urls(group))
				continue
			raise TypeError(
				f"Expected URL group as dict[str, str] or list[str], got {type(group).__name__}."
			)
		return flattened

	@staticmethod
	def _ensure_str_urls(group: Iterable[Any]) -> list[str]:
		"""Validate and normalize one URL group."""
		normalized: list[str] = []
		for url in group:
			if not isinstance(url, str):
				raise TypeError(f"Expected URL to be str, got {type(url).__name__}.")
			normalized.append(url)
		return normalized