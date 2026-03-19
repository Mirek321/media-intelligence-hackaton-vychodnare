import asyncio

import numpy as np

from src.analyzer.base import ArticleInput
from src.analyzer.strategies import topic_classifier as tc


class FakeSentenceTransformer:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(
        self,
        text,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
        batch_size: int | None = None,
    ):
        # Startup topic embedding path: list[str] -> matrix
        if isinstance(text, list):
            vectors = np.zeros((len(text), 3), dtype=float)
            # Strong signals for first two topic labels only.
            vectors[0] = np.array([1.0, 0.0, 0.0])
            vectors[1] = np.array([0.0, 1.0, 0.0])
            return vectors

        # Article embedding path: str -> vector
        value = str(text)
        if "politics" in value.lower():
            return np.array([1.0, 0.0, 0.0])
        if "economy" in value.lower():
            return np.array([0.0, 1.0, 0.0])
        return np.array([0.0, 0.0, 1.0])


def _article(title: str, body: str = "sample body") -> ArticleInput:
    return ArticleInput(
        url_hash="h1",
        title=title,
        body=body,
        source_name="source",
        country="CZ",
    )


def test_build_input_text_applies_title_weight_and_truncation() -> None:
    article = _article("Hello", body="abcdef")

    text = tc._build_input_text(article, body_char_limit=3)

    assert text == "Hello. Hello. abc"


def test_classifier_returns_primary_topic(monkeypatch) -> None:
    monkeypatch.setattr(tc, "SentenceTransformer", FakeSentenceTransformer)
    settings = tc.TopicClassifierSettings(
        primary_threshold=0.1,
        secondary_threshold=0.1,
        drop_margin=0.0,
        max_labels=1,
    )
    classifier = tc.TopicClassifierAnalyzer(settings=settings)

    result = asyncio.run(classifier.analyze(_article("Politics update")))

    assert result["primary_topic"] == "Politics"
    assert result["topics"] == ["Politics"]
    assert "Politics" in result["topic_scores"]


def test_classifier_returns_uncategorized_when_scores_below_threshold(monkeypatch) -> None:
    monkeypatch.setattr(tc, "SentenceTransformer", FakeSentenceTransformer)
    settings = tc.TopicClassifierSettings(
        primary_threshold=0.9,
        secondary_threshold=0.8,
        drop_margin=0.01,
        max_labels=2,
    )
    classifier = tc.TopicClassifierAnalyzer(settings=settings)

    result = asyncio.run(classifier.analyze(_article("Unrelated", body="none")))

    assert result["topics"] == []
    assert result["primary_topic"] == "Uncategorized"


def test_classifier_fallback_on_internal_error(monkeypatch) -> None:
    monkeypatch.setattr(tc, "SentenceTransformer", FakeSentenceTransformer)
    classifier = tc.TopicClassifierAnalyzer()

    def _explode(article):
        raise RuntimeError("encoding failed")

    monkeypatch.setattr(classifier, "_embed_article", _explode)
    result = asyncio.run(classifier.analyze(_article("Politics")))

    assert result == {
        "topics": [],
        "topic_scores": {},
        "primary_topic": "Uncategorized",
    }
