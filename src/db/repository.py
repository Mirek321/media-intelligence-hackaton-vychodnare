"""
src/db/repository.py

Single place for all MongoDB queries. Routes import from here — no raw DB
calls in route handlers.
"""

from __future__ import annotations

from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import ASCENDING, DESCENDING
from pymongo.collection import Collection

from src.config import get_mongo_settings
from src.db.db import get_db


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _col() -> Collection:
    """Return the articles collection."""
    return get_db()[get_mongo_settings().articles_collection]


def _article_projection(include_text: bool = False) -> dict:
    """Standard projection — always strip the raw vector from API responses."""
    proj: dict[str, Any] = {
        "vector": 0,
        "text": 0 if not include_text else 1,
    }
    return proj


def _serialize(doc: dict) -> dict:
    """Convert ObjectId → str so the doc is JSON-serialisable."""
    if doc and "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def get_sources() -> list[str]:
    """Return all distinct feed_title values."""
    return _col().distinct("feed_title")


def get_countries() -> list[str]:
    """Return all distinct country codes present in the collection."""
    return _col().distinct("country")


def get_topics() -> list[str]:
    """Return all distinct enrichment topics across all articles."""
    return _col().distinct("enrichment.topics")


# ---------------------------------------------------------------------------
# Articles — list / filter
# ---------------------------------------------------------------------------

def get_articles(
    *,
    country: str | None = None,
    topic: str | None = None,
    source: str | None = None,
    enriched_only: bool = True,
    skip: int = 0,
    limit: int = 30,
) -> tuple[list[dict], int]:
    """
    Return (articles, total_count) matching the given filters.

    Hits the compound index: country_topic_date / feed_date.
    """
    query: dict[str, Any] = {}

    if country and country.lower() != "all":
        query["country"] = country.upper()
    if topic and topic.lower() != "all":
        query["enrichment.topics"] = topic.lower()
    if source and source.lower() != "all":
        query["feed_title"] = source
    if enriched_only:
        query["enrichment.status"] = "done"

    col = _col()
    total = col.count_documents(query)
    cursor = (
        col.find(query, _article_projection())
        .sort([("published_date", DESCENDING), ("_id", DESCENDING)])
        .skip(skip)
        .limit(limit)
    )
    return [_serialize(doc) for doc in cursor], total


# ---------------------------------------------------------------------------
# Articles — single
# ---------------------------------------------------------------------------

def get_article_by_id(article_id: str) -> dict | None:
    """Fetch a single article by its ObjectId string, including full text."""
    try:
        oid = ObjectId(article_id)
    except InvalidId:
        return None

    doc = _col().find_one({"_id": oid}, {"vector": 0})
    return _serialize(doc) if doc else None


# ---------------------------------------------------------------------------
# Insights — aggregated stats
# ---------------------------------------------------------------------------

def get_insights(
    *,
    country: str | None = None,
    topic: str | None = None,
    source: str | None = None,
) -> dict:
    """
    Return aggregated stats for enriched articles matching the filters:
      - total article count
      - average sentiment
      - top topics with counts
      - breakdown by country
      - breakdown by source
    """
    match: dict[str, Any] = {"enrichment.status": "done"}
    if country and country.lower() != "all":
        match["country"] = country.upper()
    if topic and topic.lower() != "all":
        match["enrichment.topics"] = topic.lower()
    if source and source.lower() != "all":
        match["feed_title"] = source

    col = _col()

    # --- overall stats ---
    overall = list(col.aggregate([
        {"$match": match},
        {"$group": {
            "_id": None,
            "total": {"$sum": 1},
            "avg_sentiment": {"$avg": "$enrichment.sentiment"},
        }},
    ]))
    total = overall[0]["total"] if overall else 0
    avg_sentiment = round(overall[0]["avg_sentiment"], 4) if overall else None

    # --- topic distribution ---
    topic_counts = list(col.aggregate([
        {"$match": match},
        {"$unwind": "$enrichment.topics"},
        {"$group": {"_id": "$enrichment.topics", "count": {"$sum": 1}}},
        {"$sort": {"count": DESCENDING}},
        {"$limit": 15},
        {"$project": {"topic": "$_id", "count": 1, "_id": 0}},
    ]))

    # --- by country ---
    by_country = list(col.aggregate([
        {"$match": match},
        {"$group": {
            "_id": "$country",
            "count": {"$sum": 1},
            "avg_sentiment": {"$avg": "$enrichment.sentiment"},
        }},
        {"$sort": {"count": DESCENDING}},
        {"$project": {
            "country": "$_id", "count": 1,
            "avg_sentiment": {"$round": ["$avg_sentiment", 4]},
            "_id": 0,
        }},
    ]))

    # --- by source ---
    by_source = list(col.aggregate([
        {"$match": match},
        {"$group": {"_id": "$feed_title", "count": {"$sum": 1}}},
        {"$sort": {"count": DESCENDING}},
        {"$limit": 20},
        {"$project": {"source": "$_id", "count": 1, "_id": 0}},
    ]))

    return {
        "total_articles": total,
        "avg_sentiment": avg_sentiment,
        "top_topics": topic_counts,
        "by_country": by_country,
        "by_source": by_source,
    }


# ---------------------------------------------------------------------------
# Media summary — enriched article summaries for a given filter
# ---------------------------------------------------------------------------

def get_media_summary(
    *,
    country: str | None = None,
    topic: str | None = None,
    source: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """
    Return enriched article summaries (title + summary + metadata) sorted by
    date, for use as a human-readable digest.
    Only articles with enrichment.status == 'done' are included.
    """
    query: dict[str, Any] = {"enrichment.status": "done"}
    if country and country.lower() != "all":
        query["country"] = country.upper()
    if topic and topic.lower() != "all":
        query["enrichment.topics"] = topic.lower()
    if source and source.lower() != "all":
        query["feed_title"] = source

    projection = {
        "title": 1,
        "url": 1,
        "author": 1,
        "published_date": 1,
        "feed_title": 1,
        "country": 1,
        "language": 1,
        "enrichment.summary": 1,
        "enrichment.topics": 1,
        "enrichment.sentiment": 1,
        # vector and text are simply omitted — not excluded — to avoid
        # the MongoDB "mixed inclusion/exclusion" error (code 31254)
    }

    cursor = (
        _col()
        .find(query, projection)
        .sort("published_date", DESCENDING)
        .limit(limit)
    )
    return [_serialize(doc) for doc in cursor]


# ---------------------------------------------------------------------------
# Semantic / vector search
# ---------------------------------------------------------------------------

def vector_search(
    query_vector: list[float],
    *,
    country: str | None = None,
    topic: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """
    Run an Atlas Vector Search query against the 'vector_index'.
    Pre-filters on country / topic / enrichment.status for efficiency.

    Requires Atlas Vector Search index named 'vector_index' with:
      - path: vector, numDimensions: 384, similarity: cosine
      - filter paths: country, enrichment.topics, enrichment.status
    """
    pipeline: list[dict[str, Any]] = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "vector",
                "queryVector": query_vector,
                "numCandidates": limit * 10,
                "limit": limit,
                # filter key omitted — pre-filtering requires each path to be
                # declared in the Atlas index definition (type: "filter").
                # We use a $match stage below instead.
            }
        },
    ]

    # Post-search filtering — runs after vector scoring.
    post_match: dict[str, Any] = {}
    if country and country.lower() != "all":
        post_match["country"] = country.upper()
    if topic and topic.lower() != "all":
        post_match["enrichment.topics"] = topic.lower()
    if post_match:
        pipeline.append({"$match": post_match})

    pipeline.append({
        "$project": {
            "title": 1,
            "url": 1,
            "author": 1,
            "published_date": 1,
            "feed_title": 1,
            "country": 1,
            "language": 1,
            "enrichment.summary": 1,
            "enrichment.topics": 1,
            "enrichment.sentiment": 1,
            "score": {"$meta": "vectorSearchScore"},
            # vector and text omitted (not excluded) — mixed inclusion/exclusion
            # in $project raises MongoDB error code 31254
        }
    })

    return [_serialize(doc) for doc in _col().aggregate(pipeline)]