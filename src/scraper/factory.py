from __future__ import annotations

from typing import Dict, Type

from src.scraper.base import BaseScraper
from src.scraper.feed_trafilatura_scraper import FeedTrafilaturaScraper
from src.scraper.trafilatura_scraper import TrafilaturaScraper


SCRAPER_REGISTRY: Dict[str, Type[BaseScraper]] = {
    "feed_trafilatura": FeedTrafilaturaScraper,
    "trafilatura": TrafilaturaScraper,
}


def available_scrapers() -> list[str]:
    """Return the list of registered scraper strategy names."""
    return sorted(SCRAPER_REGISTRY.keys())


def create_scraper(name: str) -> BaseScraper:
    """Create a scraper strategy instance from its registered name."""
    key = name.strip().lower()
    scraper_cls = SCRAPER_REGISTRY.get(key)
    if scraper_cls is None:
        options = ", ".join(available_scrapers())
        raise ValueError(f"Unknown scraper strategy '{name}'. Available: {options}")
    return scraper_cls()
