"""
src/api/routes/media.py
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from sentence_transformers import SentenceTransformer

from src.api.models.api_models import (
    ArticleDetailResponse,
    ArticleResponse,
    ArticlesResponse,
    InsightsResponse,
    MediaSummaryResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourcesResponse,
    SummaryItem,
)
from src.config import get_embedding_settings
from src.db import repository

router = APIRouter()

# One shared embedding model instance (same model used during ingestion).
# Loaded once at import time so the first request isn't slow.
_embed_model: SentenceTransformer | None = None


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(get_embedding_settings().model_name)
    return _embed_model


# ---------------------------------------------------------------------------
# Sources / meta
# ---------------------------------------------------------------------------

@router.get("/v1/sources", response_model=SourcesResponse, tags=["Meta"])
def get_sources():
    """List all available feed sources, countries, and topics."""
    return SourcesResponse(
        sources=repository.get_sources(),
        countries=repository.get_countries(),
        topics=repository.get_topics(),
    )


# ---------------------------------------------------------------------------
# Articles
# ---------------------------------------------------------------------------

@router.get("/v1/articles", response_model=ArticlesResponse, tags=["Articles"])
def list_articles(
    country: str = Query(default="all", description="Country code (CZ, DE, GLOBAL) or 'all'."),
    topic: str = Query(default="all", description="Topic slug or 'all'."),
    source: str = Query(default="all", description="Feed title / source slug or 'all'."),
    enriched_only: bool = Query(default=True, description="Only return fully enriched articles."),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=30, ge=1, le=100),
):
    """
    List articles with optional filtering by country, topic, and source.
    Results are sorted by published_date descending.
    """
    articles, total = repository.get_articles(
        country=country,
        topic=topic,
        source=source,
        enriched_only=enriched_only,
        skip=skip,
        limit=limit,
    )
    return ArticlesResponse(
        total=total,
        skip=skip,
        limit=limit,
        articles=[ArticleResponse.model_validate(a) for a in articles],
    )


@router.get("/v1/articles/{article_id}", response_model=ArticleDetailResponse, tags=["Articles"])
def get_article(article_id: str):
    """Fetch a single article by its MongoDB ObjectId, including full text."""
    doc = repository.get_article_by_id(article_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Article not found.")
    return ArticleDetailResponse.model_validate(doc)


# ---------------------------------------------------------------------------
# Media summary (digest)
# ---------------------------------------------------------------------------

@router.get("/v1/media/summary", response_model=MediaSummaryResponse, tags=["Media"])
def get_media_summary(
    topic: str = Query(default="all", description="Topic slug or 'all'."),
    country: str = Query(default="all", description="Country code or 'all'."),
    source: str = Query(default="all", description="Source slug or 'all'."),
    limit: int = Query(default=10, ge=1, le=100),
):
    """
    Return a digest of enriched article summaries filtered by topic/country/source.
    Each item includes the AI-generated summary, sentiment, and topics.
    """
    items = repository.get_media_summary(
        country=country,
        topic=topic,
        source=source,
        limit=limit,
    )
    return MediaSummaryResponse(
        topic=topic,
        country=country,
        source=source,
        limit=limit,
        items=[SummaryItem.model_validate(i) for i in items],
    )


# ---------------------------------------------------------------------------
# Insights
# ---------------------------------------------------------------------------

@router.get("/v1/insights", response_model=InsightsResponse, tags=["Insights"])
def get_insights(
    country: str = Query(default="all", description="Country code or 'all'."),
    topic: str = Query(default="all", description="Topic slug or 'all'."),
    source: str = Query(default="all", description="Source slug or 'all'."),
):
    """
    Aggregated statistics for enriched articles:
    total count, average sentiment, top topics, breakdown by country and source.
    """
    data = repository.get_insights(country=country, topic=topic, source=source)
    return InsightsResponse(**data)


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

@router.post("/v1/search", response_model=SearchResponse, tags=["Search"])
def semantic_search(body: SearchRequest):
    """
    Embed the query using the same model used during ingestion (all-MiniLM-L6-v2)
    and run an Atlas Vector Search against enriched articles.

    Requires the 'vector_index' Atlas Vector Search index to be active.
    """
    model = _get_embed_model()
    query_vector: list[float] = model.encode(body.query).tolist()

    results = repository.vector_search(
        query_vector,
        country=body.country,
        topic=body.topic,
        limit=body.limit,
    )
    return SearchResponse(query=body.query, results=[SearchResult.model_validate(r) for r in results])