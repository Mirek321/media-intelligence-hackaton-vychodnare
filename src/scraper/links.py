from typing import Dict, List


DE: Dict[str, str] = {
    "Der Spiegel": "https://www.spiegel.de/schlagzeilen/index.rss",
}

CZ: Dict[str, str] = {
    "ČT24": "https://ct24.ceskatelevize.cz/rss/hlavni-zpravy",
}

INTER: Dict[str, str] = {
    "BBC World News": "http://feeds.bbci.co.uk/news/world/rss.xml",
}

ALL_LINKS: List[Dict[str, str]] = [DE, CZ, INTER]