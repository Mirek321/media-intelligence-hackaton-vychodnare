import json
import threading
from pathlib import Path

from pymongo import UpdateOne
from pymongo.errors import BulkWriteError

from .db import get_db
from src.config import get_mongo_settings

DEBUG_DUMP_PATH = Path(__file__).with_name("txt.txt")
_DUMP_INIT_LOCK = threading.Lock()
_DUMP_INITIALIZED = False


def _as_clean_string(value: object) -> str:
    """Normalize any value to a validator-safe string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _build_article_doc(raw: dict, feed_title: object) -> dict | None:
    """Build one document matching the exact Mongo validator recipe."""
    url = _as_clean_string(raw.get("url"))
    text = _as_clean_string(raw.get("text"))

    # url and text are the minimum viable fields for dedup + downstream analysis.
    if not url or not text:
        return None

    return {
        "url": url,
        "title": _as_clean_string(raw.get("title")),
        "text": text,
        "author": _as_clean_string(raw.get("author")),
        "published_date": _as_clean_string(raw.get("published_date")),
        "feed_title": _as_clean_string(feed_title),
        "language": _as_clean_string(raw.get("language")),
        "country": _as_clean_string(raw.get("country")),
    }


def _dump_docs_to_txt(feed_title: object, docs: list[dict]) -> None:
    """Append normalized JSON docs to txt.txt before DB insertion."""
    global _DUMP_INITIALIZED

    payload = {
        "feed_title": _as_clean_string(feed_title),
        "count": len(docs),
        "documents": docs,
    }

    with _DUMP_INIT_LOCK:
        if not _DUMP_INITIALIZED:
            DEBUG_DUMP_PATH.write_text("", encoding="utf-8")
            _DUMP_INITIALIZED = True

    with DEBUG_DUMP_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False))
        f.write("\n")


def save_feed(feed: dict) -> dict:
    """
    Spracuje feed dict a uloží články do kolekcie definovanej v nastaveniach.
    """
    collection = get_db()[get_mongo_settings().articles_collection]

    feed_title = feed.get("feed_title", "")
    articles = feed.get("articles", [])

    stats = {"inserted": 0, "updated": 0, "skipped": 0, "errors": []}

    ops = []
    docs_to_insert: list[dict] = []
    for raw in articles:
        if not raw.get("scrape_success", False):
            stats["skipped"] += 1
            continue

        doc = _build_article_doc(raw, feed_title)
        if doc is None:
            stats["skipped"] += 1
            continue

        docs_to_insert.append(doc)

        # for optional in ("source_lang", "country"):
        #     if optional in raw:
        #         doc[optional] = raw[optional]

        ops.append(
            UpdateOne(
                {"url": doc["url"]},
                [
                    {
                        "$set": {
                            "enrichment.status": {
                                "$cond": [
                                    {
                                        "$or": [
                                            {"$not": ["$enrichment.status"]},
                                            {"$ne": ["$text", doc["text"]]},
                                            {"$ne": ["$title", doc["title"]]},
                                        ]
                                    },
                                    "pending",
                                    "$enrichment.status",
                                ]
                            }
                        }
                    },
                    {"$set": doc},
                ],
                upsert=True,
            )
        )

    if not ops:
        return stats

    # Save what we are about to write so payloads can be inspected easily.
    _dump_docs_to_txt(feed_title, docs_to_insert)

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