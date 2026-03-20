"""
tests/test_endpoints.py
-----------------------
Integration tests for the media endpoints.

These tests hit the real MongoDB instance — they verify that endpoints
correctly query the DB and return sensible responses, not strict schema checks.

Requirements:
  - A running MongoDB with at least a handful of articles (enriched + raw)
  - MONGO_URI / MONGO_DB env vars pointing at the test/dev database
  - Run with: pytest tests/test_endpoints.py -v
"""

import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assert_list_response(data: dict, list_key: str) -> list:
    """Assert the response has a non-empty list under list_key."""
    assert list_key in data, f"Missing key '{list_key}' in response: {data}"
    assert isinstance(data[list_key], list), f"'{list_key}' is not a list"
    assert len(data[list_key]) > 0, f"'{list_key}' is empty — is the DB populated?"
    return data[list_key]


# ---------------------------------------------------------------------------
# GET /v1/sources
# ---------------------------------------------------------------------------

class TestGetSources:
    def test_returns_200(self):
        r = client.get("/v1/sources")
        assert r.status_code == 200

    def test_response_has_sources_list(self):
        r = client.get("/v1/sources")
        data = r.json()
        sources = assert_list_response(data, "sources")
        assert all(isinstance(s, str) for s in sources)

    def test_response_has_countries_list(self):
        r = client.get("/v1/sources")
        data = r.json()
        countries = assert_list_response(data, "countries")
        assert all(isinstance(c, str) for c in countries)

    def test_response_has_topics_list(self):
        r = client.get("/v1/sources")
        data = r.json()
        topics = assert_list_response(data, "topics")
        assert all(isinstance(t, str) for t in topics)


# ---------------------------------------------------------------------------
# GET /v1/articles
# ---------------------------------------------------------------------------

class TestListArticles:
    def test_returns_200(self):
        r = client.get("/v1/articles")
        assert r.status_code == 200

    def test_response_shape(self):
        r = client.get("/v1/articles")
        data = r.json()
        assert "total" in data
        assert "articles" in data
        assert isinstance(data["total"], int)
        assert isinstance(data["articles"], list)

    def test_returns_articles_from_db(self):
        r = client.get("/v1/articles")
        data = r.json()
        assert data["total"] > 0, "DB appears empty"
        assert len(data["articles"]) > 0

    def test_each_article_has_required_fields(self):
        r = client.get("/v1/articles", params={"limit": 5})
        articles = r.json()["articles"]
        for article in articles:
            assert "_id" in article or "id" in article
            assert "title" in article
            assert "url" in article
            assert "feed_title" in article
            assert "published_date" in article

    def test_vector_not_exposed(self):
        """Raw vectors must never be returned to the client."""
        r = client.get("/v1/articles", params={"limit": 5})
        for article in r.json()["articles"]:
            assert "vector" not in article

    def test_limit_is_respected(self):
        r = client.get("/v1/articles", params={"limit": 3})
        assert len(r.json()["articles"]) <= 3

    def test_pagination_skip(self):
        r1 = client.get("/v1/articles", params={"limit": 5, "skip": 0})
        r2 = client.get("/v1/articles", params={"limit": 5, "skip": 5})
        ids1 = [a.get("_id") for a in r1.json()["articles"]]
        ids2 = [a.get("_id") for a in r2.json()["articles"]]
        # Pages must not overlap
        assert not set(ids1) & set(ids2), "Skip/limit pagination returned duplicate articles"

    def test_filter_by_country(self):
        """Pick a non-empty country from /sources and verify filtering works."""
        countries = [c for c in client.get("/v1/sources").json().get("countries", []) if c]
        if not countries:
            pytest.skip("No non-empty countries in DB")
        country = countries[0]
        r = client.get("/v1/articles", params={"country": country, "limit": 10})
        data = r.json()
        assert r.status_code == 200
        for article in data["articles"]:
            assert article.get("country") == country

    def test_filter_by_topic(self):
        """Pick a topic from /sources and verify filtering works."""
        topics = client.get("/v1/sources").json().get("topics", [])
        if not topics:
            pytest.skip("No topics in DB")
        topic = topics[0]
        r = client.get("/v1/articles", params={"topic": topic, "limit": 10})
        assert r.status_code == 200
        data = r.json()
        for article in data["articles"]:
            enrichment = article.get("enrichment") or {}
            assert topic in enrichment.get("topics", []), (
                f"Article {article.get('_id')} missing expected topic '{topic}'"
            )

    def test_filter_by_source(self):
        """Pick a source from /sources and verify filtering works."""
        sources = client.get("/v1/sources").json().get("sources", [])
        if not sources:
            pytest.skip("No sources in DB")
        source = sources[0]
        r = client.get("/v1/articles", params={"source": source, "limit": 10})
        assert r.status_code == 200
        for article in r.json()["articles"]:
            assert article.get("feed_title") == source

    def test_enriched_only_false_returns_more_articles(self):
        total_enriched = client.get("/v1/articles", params={"enriched_only": True}).json()["total"]
        total_all = client.get("/v1/articles", params={"enriched_only": False}).json()["total"]
        assert total_all >= total_enriched


# ---------------------------------------------------------------------------
# GET /v1/articles/{id}
# ---------------------------------------------------------------------------

class TestGetArticleById:
    @pytest.fixture(scope="class")
    def valid_id(self):
        """Grab a real _id from the DB for detail tests."""
        articles = client.get("/v1/articles", params={"limit": 1}).json()["articles"]
        if not articles:
            pytest.skip("No articles in DB")
        return articles[0]["_id"]

    def test_returns_200_for_valid_id(self, valid_id):
        r = client.get(f"/v1/articles/{valid_id}")
        assert r.status_code == 200

    def test_detail_contains_text_field(self, valid_id):
        """Detail endpoint must include full article text."""
        r = client.get(f"/v1/articles/{valid_id}")
        assert "text" in r.json()

    def test_detail_has_enrichment(self, valid_id):
        r = client.get(f"/v1/articles/{valid_id}")
        data = r.json()
        assert "enrichment" in data

    def test_vector_not_in_detail(self, valid_id):
        r = client.get(f"/v1/articles/{valid_id}")
        assert "vector" not in r.json()

    def test_returns_404_for_unknown_id(self):
        r = client.get("/v1/articles/000000000000000000000000")
        assert r.status_code == 404

    def test_returns_404_for_malformed_id(self):
        r = client.get("/v1/articles/not-a-valid-objectid")
        assert r.status_code == 404


# ---------------------------------------------------------------------------
# GET /v1/media/summary
# ---------------------------------------------------------------------------

class TestMediaSummary:
    def test_returns_200(self):
        r = client.get("/v1/media/summary")
        assert r.status_code == 200

    def test_response_has_items(self):
        r = client.get("/v1/media/summary")
        data = r.json()
        assert "items" in data
        assert isinstance(data["items"], list)
        assert len(data["items"]) > 0, "Summary returned no items — are articles enriched?"

    def test_items_have_summaries(self):
        """Only enriched articles are in the digest — each must have a summary."""
        r = client.get("/v1/media/summary", params={"limit": 5})
        for item in r.json()["items"]:
            enrichment = item.get("enrichment") or {}
            assert enrichment.get("summary"), (
                f"Item {item.get('_id')} has no summary in enrichment"
            )

    def test_filter_by_country_echoed_in_response(self):
        countries = [c for c in client.get("/v1/sources").json().get("countries", []) if c]
        if not countries:
            pytest.skip("No non-empty countries in DB")
        country = countries[0]
        r = client.get("/v1/media/summary", params={"country": country})
        assert r.json()["country"] == country

    def test_filter_by_topic_echoed_in_response(self):
        topics = client.get("/v1/sources").json().get("topics", [])
        if not topics:
            pytest.skip("No topics in DB")
        topic = topics[0]
        r = client.get("/v1/media/summary", params={"topic": topic})
        assert r.json()["topic"] == topic

    def test_limit_respected(self):
        r = client.get("/v1/media/summary", params={"limit": 2})
        assert len(r.json()["items"]) <= 2


# ---------------------------------------------------------------------------
# GET /v1/insights
# ---------------------------------------------------------------------------

class TestInsights:
    def test_returns_200(self):
        r = client.get("/v1/insights")
        assert r.status_code == 200

    def test_total_articles_is_positive(self):
        data = client.get("/v1/insights").json()
        assert data["total_articles"] > 0

    def test_has_top_topics(self):
        data = client.get("/v1/insights").json()
        assert_list_response(data, "top_topics")
        for entry in data["top_topics"]:
            assert "topic" in entry
            assert "count" in entry
            assert entry["count"] > 0

    def test_has_by_country(self):
        data = client.get("/v1/insights").json()
        assert_list_response(data, "by_country")
        for entry in data["by_country"]:
            assert "country" in entry
            assert "count" in entry

    def test_has_by_source(self):
        data = client.get("/v1/insights").json()
        assert_list_response(data, "by_source")
        for entry in data["by_source"]:
            assert "source" in entry
            assert "count" in entry

    def test_avg_sentiment_in_valid_range(self):
        data = client.get("/v1/insights").json()
        sentiment = data.get("avg_sentiment")
        if sentiment is not None:
            assert -1.0 <= sentiment <= 1.0

    def test_country_filter_reduces_total(self):
        countries = [c for c in client.get("/v1/sources").json().get("countries", []) if c]
        if len(countries) < 2:
            pytest.skip("Need at least 2 non-empty countries to compare totals")
        country = countries[0]
        total_all = client.get("/v1/insights").json()["total_articles"]
        total_filtered = client.get("/v1/insights", params={"country": country}).json()["total_articles"]
        assert total_filtered <= total_all


# ---------------------------------------------------------------------------
# POST /v1/search
# ---------------------------------------------------------------------------

class TestSemanticSearch:
    def test_returns_200(self):
        r = client.post("/v1/search", json={"query": "technology artificial intelligence"})
        assert r.status_code == 200

    def test_response_has_results(self):
        r = client.post("/v1/search", json={"query": "economy inflation"})
        data = r.json()
        assert "results" in data
        assert isinstance(data["results"], list)

    def test_query_echoed_in_response(self):
        query = "climate change environment"
        r = client.post("/v1/search", json={"query": query})
        assert r.json()["query"] == query

    def test_results_have_score(self):
        r = client.post("/v1/search", json={"query": "politics election government"})
        for result in r.json()["results"]:
            assert "score" in result
            assert 0.0 <= result["score"] <= 1.0

    def test_results_have_required_fields(self):
        r = client.post("/v1/search", json={"query": "sports football"})
        for result in r.json()["results"]:
            assert "title" in result
            assert "url" in result
            assert "feed_title" in result

    def test_vector_not_in_results(self):
        r = client.post("/v1/search", json={"query": "test"})
        for result in r.json()["results"]:
            assert "vector" not in result

    def test_limit_respected(self):
        r = client.post("/v1/search", json={"query": "news", "limit": 3})
        assert len(r.json()["results"]) <= 3

    def test_country_filter_applied(self):
        countries = [c for c in client.get("/v1/sources").json().get("countries", []) if c]
        if not countries:
            pytest.skip("No non-empty countries in DB")
        country = countries[0]
        r = client.post("/v1/search", json={"query": "news", "country": country, "limit": 10})
        assert r.status_code == 200
        for result in r.json()["results"]:
            assert result.get("country") == country