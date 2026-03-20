from pymongo import UpdateOne
from pymongo.errors import BulkWriteError

from .db import get_db
from src.config import get_mongo_settings


def save_feed(feed: dict) -> dict:
    """
    Spracuje feed dict a uloží články do kolekcie definovanej v nastaveniach.
    """
    collection = get_db()[get_mongo_settings().articles_collection]

    feed_title = feed.get("feed_title", "")
    articles = feed.get("articles", [])

    stats = {"inserted": 0, "updated": 0, "skipped": 0, "errors": []}

    ops = []
    for raw in articles:
        if not raw.get("scrape_success", False):
            stats["skipped"] += 1
            continue

        doc = {
            "url":            raw["url"],
            "title":          raw["title"],
            "text":           raw["text"],
            "author":         raw.get("author", ""),
            "published_date": raw.get("published_date", ""),
            "feed_title":     feed_title,
            "language":       raw.get("language", ""),
            "country":        raw.get("country", ""),
        }

        # for optional in ("source_lang", "country"):
        #     if optional in raw:
        #         doc[optional] = raw[optional]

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
        stats["inserted"] = e.details.get("nInserted", 0)
        stats["updated"]  = e.details.get("nModified", 0)
        stats["errors"]   = [
            {"index": err["index"], "code": err["code"], "msg": err["errmsg"]}
            for err in e.details.get("writeErrors", [])
        ]

    return stats