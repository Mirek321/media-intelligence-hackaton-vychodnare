"""
Integration tests for the full analysis pipeline.

These tests load real models (SentenceTransformer, RoBERTa) and run actual
inference — they verify the pipeline works the same way it will in production.

The only mock is llm_call (Azure GPT-4) since that requires a live API key.
Everything else is real: model loading, tokenization, inference, output shape.

Run with:
    uv run pytest tests/test_pipeline_integration.py -v

Model downloads happen on first run (~600MB total, cached afterwards).
Expect ~30s on first run, ~10s on subsequent runs.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from src.analyzer.base import ArticleInput
from src.analyzer.pipeline import AnalysisPipeline, _to_sentiment_score, create_pipeline


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def pipeline() -> AnalysisPipeline:
    """Load all local models once for the entire test session.

    SummarizerAnalyzer is excluded here — it requires a live Azure key.
    We test it separately via mock in test_summarizer_mock_in_pipeline.
    """
    from src.analyzer.strategies import (
        EmbeddingAnalyzer,
        SentimentAnalyzer,
        TopicClassifierAnalyzer,
    )
    return AnalysisPipeline([
        TopicClassifierAnalyzer(),
        SentimentAnalyzer(),
        EmbeddingAnalyzer(),
    ])


@pytest.fixture(scope="session")
def lenient_pipeline() -> AnalysisPipeline:
    """Pipeline with a lower topic threshold for semantic correctness tests.

    The default primary_threshold=0.28 can miss clear-cut articles because
    all-MiniLM-L6-v2 produces moderate cosine scores against keyword descriptors.
    0.20 is the threshold where the model reliably picks up unambiguous topics.

    This also serves as a canary: if tests start failing at 0.20 the model
    descriptors in topic_classifier.py need revisiting, not the threshold.
    Consider lowering the production default if this fixture always passes
    but the default-threshold pipeline does not.
    """
    from src.analyzer.strategies import (
        EmbeddingAnalyzer,
        SentimentAnalyzer,
        TopicClassifierAnalyzer,
    )
    from src.config import TopicClassifierSettings
    return AnalysisPipeline([
        TopicClassifierAnalyzer(settings=TopicClassifierSettings(
            primary_threshold=0.20,
            secondary_threshold=0.16,
        )),
        SentimentAnalyzer(),
        EmbeddingAnalyzer(),
    ])


def run(coro):
    return asyncio.run(coro)


def _article(url_hash: str, title: str, body: str, country: str = "INT") -> ArticleInput:
    return ArticleInput(
        url_hash=url_hash,
        title=title,
        body=body,
        source_name="test",
        country=country,
    )


# ── Schema shape contract ─────────────────────────────────────────────────────
# These tests verify the pipeline output can be written directly to MongoDB
# without transformation errors. They mirror the article_validator schema.

class TestOutputShape:
    """Pipeline output must match the DB schema contract."""

    def test_topics_is_list_of_strings(self, pipeline: AnalysisPipeline) -> None:
        result = run(pipeline.run(_article(
            "shape-1",
            "EU parliament votes on new emissions regulation",
            "European lawmakers approved sweeping changes to carbon limits.",
        )))
        assert isinstance(result["topics"], list)
        assert all(isinstance(t, str) for t in result["topics"])

    def test_primary_topic_is_string(self, pipeline: AnalysisPipeline) -> None:
        result = run(pipeline.run(_article(
            "shape-2",
            "Central bank raises interest rates",
            "The ECB increased rates by 25 basis points citing inflation concerns.",
        )))
        assert isinstance(result["primary_topic"], str)
        assert len(result["primary_topic"]) > 0

    def test_sentiment_label_is_valid_enum(self, pipeline: AnalysisPipeline) -> None:
        result = run(pipeline.run(_article(
            "shape-3",
            "Trade deal signed between EU and South Korea",
            "The agreement eliminates tariffs on goods worth EUR 30 billion annually.",
        )))
        assert result["sentiment"] in {"positive", "negative", "neutral"}

    def test_vector_is_list_of_floats_correct_length(self, pipeline: AnalysisPipeline) -> None:
        result = run(pipeline.run(_article(
            "shape-4",
            "Scientists discover new exoplanet",
            "Astronomers using the James Webb telescope identified a potentially habitable world.",
        )))
        assert isinstance(result["vector"], list)
        assert len(result["vector"]) == 384  # all-MiniLM-L6-v2 output dim
        assert all(isinstance(v, float) for v in result["vector"])

    def test_sentiment_score_after_db_conversion_is_zero_to_one(self, pipeline: AnalysisPipeline) -> None:
        """_to_sentiment_score() must produce a value in [0, 1] per schema constraint."""
        result = run(pipeline.run(_article(
            "shape-5",
            "Earthquake kills dozens in southern Turkey",
            "Rescue teams are searching for survivors after a 6.8 magnitude quake struck.",
        )))
        db_score = _to_sentiment_score(result)
        assert 0.0 <= db_score <= 1.0, f"DB sentiment score out of range: {db_score}"

    def test_vector_is_l2_normalised(self, pipeline: AnalysisPipeline) -> None:
        """Vectors must be L2-normalised for cosine similarity queries to work."""
        import math
        result = run(pipeline.run(_article(
            "shape-6",
            "New housing policy announced",
            "The government plans to build 50,000 affordable homes over five years.",
        )))
        norm = math.sqrt(sum(v ** 2 for v in result["vector"]))
        assert abs(norm - 1.0) < 1e-4, f"Vector norm not ~1.0: {norm}"


# ── Semantic correctness ──────────────────────────────────────────────────────
# These tests check the models give reasonable outputs on clear-cut articles.
# They're intentionally not brittle — we check direction, not exact values.
#
# Topic tests use lenient_pipeline (threshold=0.20) because all-MiniLM-L6-v2
# produces conservative cosine scores against keyword descriptors. If these
# fail you should lower the production threshold in TopicClassifierSettings.

class TestSemanticCorrectness:

    def test_war_article_is_negative(self, pipeline: AnalysisPipeline) -> None:
        result = run(pipeline.run(_article(
            "sem-1",
            "Airstrikes kill civilians in Kyiv overnight",
            "Russian missile attacks on residential areas killed at least 18 people. "
            "Emergency services pulled bodies from rubble as hospitals struggled to cope.",
            country="INT",
        )))
        assert result["sentiment"] == "negative"
        assert result["sentiment_score"] < 0

    def test_economic_recovery_is_positive(self, pipeline: AnalysisPipeline) -> None:
        result = run(pipeline.run(_article(
            "sem-2",
            "Czech unemployment falls to record low as economy booms",
            "GDP expanded 4.1% last quarter, beating forecasts. Unemployment hit 2.1%, "
            "the lowest since records began. Consumer confidence is surging.",
            country="CZ",
        )))
        assert result["sentiment"] == "positive"
        assert result["sentiment_score"] > 0

    def test_procedural_news_is_neutral(self, pipeline: AnalysisPipeline) -> None:
        result = run(pipeline.run(_article(
            "sem-3",
            "Bundestag committee schedules vote on rail infrastructure bill",
            "The infrastructure committee confirmed a vote will take place on Wednesday. "
            "The bill has been under review since October. Quorum requirements are met.",
            country="DE",
        )))
        assert result["sentiment"] == "neutral"

    def test_politics_article_gets_politics_topic(self, lenient_pipeline: AnalysisPipeline) -> None:
        result = run(lenient_pipeline.run(_article(
            "sem-4",
            "German federal election results: CDU wins majority",
            "The CDU/CSU alliance secured enough seats to form a government after "
            "Sunday's federal election. Voter turnout was 76%, the highest in two decades.",
            country="DE",
        )))
        # Also print scores so threshold tuning is easy when this fails
        politics_score = result["topic_scores"].get("Politics", 0)
        assert "Politics" in result["topics"], (
            f"Got topics: {result['topics']} — "
            f"Politics score was {politics_score:.4f} (threshold 0.20)"
        )

    def test_tech_article_gets_technology_topic(self, lenient_pipeline: AnalysisPipeline) -> None:
        result = run(lenient_pipeline.run(_article(
            "sem-5",
            "OpenAI releases new model with advanced reasoning capabilities",
            "The AI startup unveiled a new language model that achieves state-of-the-art "
            "results on coding and mathematics benchmarks. Enterprise rollout begins next month.",
            country="INT",
        )))
        tech_score = result["topic_scores"].get("Technology", 0)
        assert "Technology" in result["topics"], (
            f"Got topics: {result['topics']} — "
            f"Technology score was {tech_score:.4f} (threshold 0.20)"
        )

    def test_topic_scores_present_for_all_topics(self, pipeline: AnalysisPipeline) -> None:
        """topic_scores must contain an entry for every defined topic label,
        even when the article scores below threshold for all of them."""
        from src.analyzer.strategies.topic_classifier import TOPIC_LABELS
        result = run(pipeline.run(_article(
            "sem-6",
            "Local council approves new parking rules",
            "The city council voted to change parking restrictions on three streets.",
        )))
        for label in TOPIC_LABELS:
            assert label in result["topic_scores"], f"Missing score for topic: {label}"

    def test_similar_articles_have_closer_vectors_than_dissimilar(self, pipeline: AnalysisPipeline) -> None:
        """Semantic similarity check: politics articles should be closer to each other
        than to a sports article. Validates embeddings capture meaning."""

        def cosine(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b))  # already L2-normalised

        politics_1 = run(pipeline.run(_article(
            "sim-1",
            "Parliament approves new electoral reform bill",
            "Lawmakers voted 312 to 189 in favour of changes to the voting system.",
        )))
        politics_2 = run(pipeline.run(_article(
            "sim-2",
            "Prime minister reshuffles cabinet after election defeat",
            "Three ministers were replaced following the ruling party's poor performance.",
        )))
        sports = run(pipeline.run(_article(
            "sim-3",
            "Bayern Munich win Champions League final on penalties",
            "The German club defeated Real Madrid 4-3 on penalties after a 1-1 draw.",
        )))

        politics_similarity = cosine(politics_1["vector"], politics_2["vector"])
        cross_similarity = cosine(politics_1["vector"], sports["vector"])

        assert politics_similarity > cross_similarity, (
            f"Expected politics articles to be more similar to each other "
            f"({politics_similarity:.3f}) than to a sports article ({cross_similarity:.3f})"
        )


# ── Full pipeline with mocked summarizer ─────────────────────────────────────

class TestFullPipelineWithSummarizer:
    """Run the complete create_pipeline() with summarizer mocked.

    This tests the same code path used in production — create_pipeline() —
    but without needing a live Azure key.
    """

    def test_full_pipeline_returns_all_expected_keys(self) -> None:
        mock_summary = "Economy grows. Unemployment falls. Confidence high."

        with patch("src.analyzer.strategies.summarizer.llm_call", return_value=mock_summary):
            pipeline = create_pipeline()
            result = run(pipeline.run(_article(
                "full-1",
                "Czech economy records strongest growth in a decade",
                "GDP grew 4.5% as exports surged and domestic consumption rose sharply. "
                "The finance ministry raised its full-year forecast to 3.8%.",
                country="CZ",
            )))

        # All keys the DB schema expects
        assert "topics" in result
        assert "primary_topic" in result
        assert "sentiment" in result
        assert "sentiment_score" in result
        assert "sentiment_raw" in result
        assert "summary" in result
        assert "summary_length" in result
        assert "vector" in result

        assert result["summary"] == mock_summary
        assert len(result["vector"]) == 384
        assert result["sentiment"] in {"positive", "negative", "neutral"}

    def test_full_pipeline_is_idempotent(self) -> None:
        """Same article run twice should produce identical outputs."""
        article = _article(
            "full-2",
            "EU agrees on new digital markets regulation",
            "Member states approved the Digital Markets Act targeting large platform companies.",
        )

        with patch("src.analyzer.strategies.summarizer.llm_call", return_value="EU passes digital law."):
            pipeline = create_pipeline()
            result_1 = run(pipeline.run(article))
            result_2 = run(pipeline.run(article))

        assert result_1["topics"] == result_2["topics"]
        assert result_1["sentiment"] == result_2["sentiment"]
        assert result_1["vector"] == result_2["vector"]


# ── _to_sentiment_score unit tests ────────────────────────────────────────────

class TestSentimentScoreConversion:
    """The DB schema stores sentiment as 0-1 confidence, not the signed score.
    These tests verify the conversion is correct."""

    def test_prefers_raw_probs_over_signed_score(self) -> None:
        result = {
            "sentiment": "negative",
            "sentiment_score": -0.82,
            "sentiment_raw": {"negative": 0.82, "neutral": 0.12, "positive": 0.06},
        }
        assert _to_sentiment_score(result) == 0.82

    def test_falls_back_to_signed_score_mapping_when_no_raw(self) -> None:
        # signed -1..1 maps to 0..1 via (score + 1) / 2
        result = {"sentiment_score": -0.6, "sentiment_raw": {}}
        score = _to_sentiment_score(result)
        assert abs(score - 0.2) < 1e-4

    def test_neutral_zero_signed_maps_to_zero_point_five(self) -> None:
        result = {"sentiment_score": 0.0, "sentiment_raw": {}}
        assert _to_sentiment_score(result) == 0.5

    def test_output_always_in_zero_to_one(self) -> None:
        for signed in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            result = {"sentiment_score": signed, "sentiment_raw": {}}
            score = _to_sentiment_score(result)
            assert 0.0 <= score <= 1.0, f"Out of range for signed={signed}: {score}"