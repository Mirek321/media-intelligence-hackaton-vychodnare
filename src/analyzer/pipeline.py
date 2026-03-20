"""
pipeline.py
-----------
Two public surfaces:

1.  AnalysisPipeline — runs a list of BaseAnalyzer strategies on one article.
    (unchanged from original)

2.  create_pipeline() — singleton factory; call once at app startup.
    Returns a fully-initialised pipeline with all strategies loaded.

3.  enrich_articles(pipeline) — async runner that pulls unenriched articles
    from MongoDB, runs the pipeline, and writes results back.

Typical usage
-------------
From FastAPI lifespan:

    from src.analyzer.pipeline import create_pipeline, enrich_articles

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = create_pipeline()
        yield

Trigger enrichment (e.g. after scrape, or on a schedule):

    count = await enrich_articles(app.state.pipeline)
"""

from __future__ import annotations

import logging

from src.analyzer.base import ArticleInput, BaseAnalyzer

logger = logging.getLogger(__name__)


# ── Core pipeline (unchanged) ─────────────────────────────────────────────

class AnalysisPipeline:
    """Runs all strategies in order and merges their output.

    If a strategy fails, logs the error and continues — never crashes.
    """

    def __init__(self, strategies: list[BaseAnalyzer]) -> None:
        """Store ordered analyzer strategies for reuse across articles."""
        self.strategies = strategies

    async def run(self, article: ArticleInput) -> dict:
        """Run all strategies and merge partial outputs into one dict."""
        result: dict = {}
        for strategy in self.strategies:
            name = strategy.__class__.__name__
            try:
                partial = await strategy.analyze(article)
                result.update(partial)
                logger.debug("%s completed for %s", name, article.url_hash)
            except Exception as exc:
                logger.error("%s failed for %s: %s", name, article.url_hash, exc)
        return result


# ── Singleton factory ─────────────────────────────────────────────────────

_pipeline: AnalysisPipeline | None = None


def create_pipeline() -> AnalysisPipeline:
    """Load all strategies once and return a ready-to-use pipeline.

    Subsequent calls return the same cached instance — safe to call
    multiple times (e.g. from different FastAPI routes).

    Strategy load order:
        1. TopicClassifierAnalyzer  — local model, CPU
        2. SentimentAnalyzer        — local model, CPU
        3. EmbeddingAnalyzer        — local model, CPU (offloaded to thread)
        4. SummarizerAnalyzer       — Azure LLM call, I/O bound, slowest
    """
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    # Late imports so model loading only happens when this function is called,
    # not at module import time.
    from src.analyzer.strategies import (
        EmbeddingAnalyzer,
        SentimentAnalyzer,
        SummarizerAnalyzer,
        TopicClassifierAnalyzer,
    )

    logger.info("Initialising analysis pipeline...")
    _pipeline = AnalysisPipeline([
        TopicClassifierAnalyzer(),
        SentimentAnalyzer(),
        EmbeddingAnalyzer(),
        SummarizerAnalyzer(),   # LLM last — most expensive
    ])
    logger.info("Pipeline ready with %d strategies", len(_pipeline.strategies))
    return _pipeline


# ── MongoDB enrichment runner ─────────────────────────────────────────────

def _to_sentiment_score(result: dict) -> float:
    """Map analyzer output to a 0-1 confidence score.

    The DB schema stores sentiment as double 0-1 (confidence of the predicted
    class), not the signed -1..1 score the analyzer uses internally.

    Priority:
      1. Use sentiment_raw (softmax probs) — most accurate.
      2. Fall back to mapping signed score: (score + 1) / 2.
    """
    raw: dict[str, float] = result.get("sentiment_raw", {})
    if raw:
        return round(float(max(raw.values())), 4)
    signed = float(result.get("sentiment_score", 0.0))
    return round((signed + 1.0) / 2.0, 4)


async def enrich_articles(pipeline: AnalysisPipeline) -> int:
    """Fetch unenriched articles from MongoDB, run pipeline, write back results.

    Targets articles where:
      - enrichment field is missing entirely, OR
      - enrichment.status == "pending"

    Writes per the DB schema:
      - enrichment.status  → "done"
      - enrichment.topics  → list[str]
      - enrichment.sentiment → float 0-1 (confidence score)
      - enrichment.summary → str
      - vector             → list[float]  (top-level, outside enrichment)

    Returns:
        Number of articles processed.
    """
    from src.config import get_mongo_settings
    from src.db.db import get_db

    mongo = get_mongo_settings()
    collection = get_db()[mongo.articles_collection]

    query = {"$or": [
        {"enrichment": {"$exists": False}},
        {"enrichment.status": "pending"},
    ]}
    projection = {
        "_id": 1,
        "title": 1,
        "text": 1,
        "feed_title": 1,
        "country": 1,
    }

    total = 0
    cursor = collection.find(query, projection)

    for doc in cursor:
        article = ArticleInput(
            url_hash=str(doc["_id"]),
            title=doc.get("title") or "",
            body=doc.get("text") or "",
            source_name=doc.get("feed_title") or "",
            country=doc.get("country") or "",
        )

        result = await pipeline.run(article)

        summary_text = str(result.get("summary", "")).strip()
        enrichment_status = "done" if summary_text else "pending"

        set_fields: dict = {
            "enrichment.status": enrichment_status,
            "enrichment.topics": result.get("topics", []),
            "enrichment.sentiment": _to_sentiment_score(result),
        }
        if summary_text:
            set_fields["enrichment.summary"] = summary_text

        # vector lives at the top level per schema
        if "vector" in result:
            set_fields["vector"] = result["vector"]

        collection.update_one({"_id": doc["_id"]}, {"$set": set_fields})
        total += 1

        if total % 10 == 0:
            logger.info("Enriched %d articles", total)

    logger.info("Enrichment complete — %d articles processed", total)
    return total