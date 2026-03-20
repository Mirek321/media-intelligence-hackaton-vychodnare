from pymongo import MongoClient
from pymongo.errors import BulkWriteError
from pymongo import UpdateOne

from .db import get_db


def save_feed(feed: dict) -> dict:
    """
    Spracuje feed dict a uloží články do kolekcie 'article'.

    Vstupný feed má štruktúru:
    {
        "feed_url": "...",
        "feed_title": "...",
        "articles": [
            {
                "url": "...",
                "title": "...",
                "text": "...",
                "author": "...",
                "published_date": "...",
                "scrape_success": True,
                "error": None
            },
            ...
        ]
    }

    Vráti dict so štatistikami: {"inserted": int, "updated": int, "skipped": int, "errors": list}
    """
    db = get_db()
    collection = db["article"]

    feed_title = feed.get("feed_title", "")
    articles = feed.get("articles", [])

    stats = {"inserted": 0, "updated": 0, "skipped": 0, "errors": []}

    ops = []
    for raw in articles:
        # Preskočiť neúspešne scrapnuté články
        if not raw.get("scrape_success", False):
            stats["skipped"] += 1
            continue

        # Namapovať na schému kolekcie
        doc = {
            "url":            raw["url"],
            "title":          raw["title"],
            "text":           raw["text"],
            "author":         raw.get("author", ""),
            "published_date": raw.get("published_date", ""),
            "feed_title":     feed_title,
        }

        # Voliteľné polia – pridať len ak existujú v raw
        for optional in ("source_lang", "country"):
            if optional in raw:
                doc[optional] = raw[optional]

        # Upsert podľa URL (prirodzený unikátny kľúč článku)
        ops.append(
            UpdateOne(
                {"url": doc["url"]},
                {"$set": doc},
                upsert=True,
            )
        )

    if not ops:
        return stats

    try:
        result = collection.bulk_write(ops, ordered=False)
        stats["inserted"] = result.upserted_count
        stats["updated"]  = result.modified_count
    except BulkWriteError as e:
        # Čiastočný úspech – zaznamenať chyby, ale neprerušiť pipeline
        stats["inserted"] = e.details.get("nInserted", 0)
        stats["updated"]  = e.details.get("nModified", 0)
        stats["errors"]   = [
            {"index": err["index"], "code": err["code"], "msg": err["errmsg"]}
            for err in e.details.get("writeErrors", [])
        ]

    return stats