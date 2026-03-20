"""
src/api/models/api_models.py
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str


# ---------------------------------------------------------------------------
# Sources / meta
# ---------------------------------------------------------------------------

class SourcesResponse(BaseModel):
    sources: list[str]
    countries: list[str]
    topics: list[str]


# ---------------------------------------------------------------------------
# Articles
# ---------------------------------------------------------------------------

class EnrichmentInfo(BaseModel):
    status: str | None = None
    topics: list[str] = []
    sentiment: float | None = None
    summary: str | None = None


class ArticleResponse(BaseModel):
    id: str = Field(alias="_id")
    url: str
    title: str
    author: str
    published_date: str
    feed_title: str
    country: str
    language: str
    enrichment: EnrichmentInfo | None = None

    model_config = {"populate_by_name": True}


class ArticlesResponse(BaseModel):
    total: int
    skip: int
    limit: int
    articles: list[ArticleResponse]


class ArticleDetailResponse(ArticleResponse):
    """Single article — includes full text."""
    text: str = ""


# ---------------------------------------------------------------------------
# Media summary (digest)
# ---------------------------------------------------------------------------

class SummaryItem(BaseModel):
    id: str = Field(alias="_id")
    url: str
    title: str
    author: str
    published_date: str
    feed_title: str
    country: str
    language: str
    enrichment: EnrichmentInfo | None = None

    model_config = {"populate_by_name": True}


class MediaSummaryResponse(BaseModel):
    topic: str
    country: str
    source: str
    limit: int
    items: list[SummaryItem]


# ---------------------------------------------------------------------------
# Insights
# ---------------------------------------------------------------------------

class TopicCount(BaseModel):
    topic: str
    count: int


class CountryStats(BaseModel):
    country: str
    count: int
    avg_sentiment: float | None = None


class SourceCount(BaseModel):
    source: str
    count: int


class InsightsResponse(BaseModel):
    total_articles: int
    avg_sentiment: float | None = None
    top_topics: list[TopicCount]
    by_country: list[CountryStats]
    by_source: list[SourceCount]


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

class SearchResult(BaseModel):
    id: str = Field(alias="_id")
    url: str
    title: str
    author: str
    published_date: str
    feed_title: str
    country: str
    language: str
    score: float
    enrichment: EnrichmentInfo | None = None

    model_config = {"populate_by_name": True}


class SearchRequest(BaseModel):
    query: str = Field(..., description="Free-text query to embed and search against.")
    country: str = Field(default="all", description="Country code or 'all'.")
    topic: str = Field(default="all", description="Topic name or 'all'.")
    limit: int = Field(default=10, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]