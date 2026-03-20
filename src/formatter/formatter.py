from __future__ import annotations

import json
import os
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict

from .translator import translate_batch
from src.scraper.links import ALL_LINKS

NEWLINES_RE = re.compile(r'[\n\r\t]+')
SPACES_RE = re.compile(r'\s+')

TRANSLATION_WORKERS = max(1, int(os.getenv("TRANSLATION_WORKERS", "2")))
TRANSLATION_BATCH_SIZE = max(1, int(os.getenv("TRANSLATION_BATCH_SIZE", "4")))

FEED_URL_LANGUAGES: dict[str, str] = {}
for item in ALL_LINKS:
    feed_url = item.get("link", "").strip()
    language = item.get("language", "").strip().title()
    if feed_url and language:
        FEED_URL_LANGUAGES[feed_url] = language


class ArticleFormatter:
    """Clean and translate raw scraped articles.

    Usage::

        formatter = ArticleFormatter(raw_articles)
        formatted = formatter.run()
    """

    def __init__(self, raw_articles: list[Dict[str, Any]]) -> None:
        self._raw_articles = raw_articles

    def run(self) -> list[Dict[str, Any]]:
        """Clean all articles, then translate non-English feeds."""
        feeds = self._clean(self._raw_articles)
        feeds = self._translate_all(feeds)
        return feeds

    def run_to_file(self, path: Path) -> None:
        """Clean, translate, and write each feed to a JSON file as it completes.

        Writes a JSON array incrementally so the full dataset is never held
        in memory at once. Partial results are preserved if the run is interrupted.
        """
        feeds = self._clean(self._raw_articles)
        with open(path, "w", encoding="utf-8") as f:
            f.write("[\n")
            for i, feed in enumerate(feeds):
                print(feed["feed_title"])
                self._translate_feed(feed)
                chunk = json.dumps(feed, ensure_ascii=False, indent=2)
                f.write(chunk)
                if i < len(feeds) - 1:
                    f.write(",\n")
                f.flush()
            f.write("\n]")

    # ------------------------------------------------------------------ #
    # Cleaning                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _clean_text(text: str) -> str:
        if not text:
            return ""
        text = NEWLINES_RE.sub(' ', text)
        text = SPACES_RE.sub(' ', text)
        return text.strip()

    @staticmethod
    def _clean_article(article: Dict[str, Any]) -> Dict[str, Any]:
        if article.get("text"):
            article["text"] = ArticleFormatter._clean_text(article["text"])
        return article

    def _clean(self, raw_articles: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
        for feed in raw_articles:
            with ThreadPoolExecutor() as executor:
                feed["articles"] = list(
                    executor.map(self._clean_article, feed["articles"])
                )
        return raw_articles

    # ------------------------------------------------------------------ #
    # Translation                                                          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _translate_article_batch(articles: list[Dict[str, Any]], lang: str) -> list[Dict[str, Any]]:
        """Translate a batch of articles in one API call to reduce request count."""
        flat_texts: list[str] = []
        for article in articles:
            flat_texts.append(article.get("title", ""))
            flat_texts.append(article.get("text", ""))

        translated = translate_batch(flat_texts, lang)
        for i, article in enumerate(articles):
            article["title"] = translated[i * 2]
            article["text"] = translated[i * 2 + 1]
        return articles

    def _translate_feed(self, feed: Dict[str, Any]) -> Dict[str, Any]:
        lang = FEED_URL_LANGUAGES.get(feed.get("feed_url", ""))
        if not lang:
            return feed
        if lang == "English":
            return feed

        articles = feed["articles"]
        translated: list[Dict[str, Any] | None] = [None] * len(articles)
        print(f"[translate] {feed.get('feed_title') or feed.get('feed_url')} ({len(articles)} articles, lang={lang})")

        batches: list[tuple[int, list[Dict[str, Any]]]] = []
        for start in range(0, len(articles), TRANSLATION_BATCH_SIZE):
            end = min(start + TRANSLATION_BATCH_SIZE, len(articles))
            batches.append((start, articles[start:end]))

        with ThreadPoolExecutor(max_workers=min(TRANSLATION_WORKERS, max(1, len(batches)))) as executor:
            future_to_index = {
                executor.submit(self._translate_article_batch, batch_articles, lang): start
                for start, batch_articles in batches
            }
            completed = 0
            for future in as_completed(future_to_index):
                start = future_to_index[future]
                translated_batch = future.result()
                for offset, article in enumerate(translated_batch):
                    translated[start + offset] = article
                    completed += 1
                if completed % 5 == 0 or completed == len(articles):
                    print(f"[translate] progress {completed}/{len(articles)} for {feed.get('feed_title') or feed.get('feed_url')}")

        feed["articles"] = translated
        return feed

    def _translate_all(self, feeds: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
        for feed in feeds:
            print(feed["feed_title"])
            self._translate_feed(feed)
        return feeds


def format_one_feed(raw_feed: Dict[str, Any]) -> Dict[str, Any]:
    """Format exactly one feed to avoid accidental list slicing patterns."""
    formatter = ArticleFormatter([])
    feed = formatter._clean([raw_feed])[0]
    return formatter._translate_feed(feed)