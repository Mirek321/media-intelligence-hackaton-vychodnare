from __future__ import annotations

import atexit
import json
import time
from typing import Any, Dict, List, Sequence

from src.config import get_settings
from src.scraper.news_feed_scraper import NewsFeedScraper
from src.scraper.base import UrlGroup
from src.scraper.links import ALL_LINKS
from src.formatter.formatter import format_articles
from src.formatter.translator import translate_to_english
from pathlib import Path
import json
import asyncio

OUTPUT_FILE = Path("data/articles.json") 

def run_scraping_pipeline(
	urls: Sequence[UrlGroup] | None = None,
	**scraper_kwargs: Any,
) -> list[Dict[str, Any]]:
	"""Run scraping with feed-based scraper and configured concurrency."""
	t0 = time.perf_counter()
	settings = get_settings()
	scraper = NewsFeedScraper()
	target_urls: Sequence[Dict[str, str] | list[str]] | List[Dict[str, str]] = urls if urls is not None else ALL_LINKS
	if "article_workers" not in scraper_kwargs:
		scraper_kwargs["article_workers"] = max(2, min(6, settings.scraper_max_workers))

	timing_requested = bool(scraper_kwargs.get("timing", True))
	provided_timing_hook = scraper_kwargs.get("timing_hook")
	collected_timing: list[Dict[str, Any]] = []

	if timing_requested:
		def _collect_timing(metric: Dict[str, Any]) -> None:
			collected_timing.append(metric)
			if callable(provided_timing_hook):
				provided_timing_hook(metric)

		scraper_kwargs["timing"] = False
		scraper_kwargs["timing_hook"] = _collect_timing
	else:
		if callable(provided_timing_hook):
			scraper_kwargs["timing_hook"] = provided_timing_hook

	results = scraper.run(
		target_urls,
		max_workers=settings.scraper_max_workers,
		**scraper_kwargs,
	)

	total_elapsed = time.perf_counter() - t0
	total_feeds = len(results)
	total_entries_seen = sum(int(item.get("total_entries_seen", 0)) for item in results)
	entries_seen_per_feed = [
		{
			"feed_url": item.get("feed_url"),
			"entries_seen": int(item.get("total_entries_seen", 0)),
		}
		for item in results
	]
	total_articles = sum(len(item.get("articles", [])) for item in results)
	total_successful_feeds = sum(1 for item in results if item.get("scrape_success"))
	total_successful_articles = sum(int(item.get("successful_articles", 0)) for item in results)
	timing_print_at_exit = bool(scraper_kwargs.get("timing_print_at_exit", True))

	log_lines: list[str] = []

	if timing_requested:
		for metric in collected_timing:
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
				"feed_workers": settings.scraper_max_workers,
				"article_workers": scraper_kwargs.get("article_workers"),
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

	return results

def run_formatter_pipeline() -> list[Dict[str, Any]]:
    """Run formatter and translation of the text"""
    raw_articles = run_scraping_pipeline(urls=ALL_LINKS)

    formatted_articles = format_articles(raw_articles)

    for feed in formatted_articles:
        print(feed["feed_title"])
        if feed["feed_title"] == "DER SPIEGEL - Schlagzeilen":
            for article in feed["articles"]:
                article["title"] = translate_to_english(article["title"], "German")
                article["text"] = translate_to_english(article["text"], "German")
        elif feed["feed_title"] == "ČT24 — Výběr redakce":
            for article in feed["articles"]:
                article["title"] = translate_to_english(article["title"], "Czech")
                article["text"] = translate_to_english(article["text"], "Czech")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(formatted_articles, f, ensure_ascii=False, indent=2)
    return formatted_articles