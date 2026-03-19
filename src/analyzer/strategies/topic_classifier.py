"""
TopicClassifierAnalyzer
------------------------
Multi-label topic classification using sentence-transformers embeddings.

Strategy:
  1. At startup, encode all topic label descriptors once → cached numpy matrix
  2. Per article, encode title + first ~500 chars of body
  3. Cosine similarity against topic matrix → threshold for multi-label output

Model: all-MiniLM-L6-v2
  - 80MB, English-optimised, ~80ms/article on CPU
  - 384-dimensional embeddings

Dependencies:
  pip install sentence-transformers scikit-learn numpy
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.analyzer.base import ArticleInput, BaseAnalyzer
from src.config import TopicClassifierSettings, get_topic_classifier_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
# Each topic has a short label plus a richer descriptor sentence.
# The descriptor is what actually gets embedded — it gives the model more
# semantic surface area than a single word like "Politics".
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TopicDefinition:
    label: str          # the clean string stored in MongoDB / returned by API
    descriptor: str     # embedded at startup; never exposed externally


TOPICS: list[TopicDefinition] = [
    TopicDefinition("Politics",
        "government, elections, parliament, political parties, democracy, legislation, ministers, senate, congress"),
    TopicDefinition("Economy",
        "economy, GDP, inflation, unemployment, trade, markets, fiscal policy, recession, growth, budget"),
    TopicDefinition("Technology",
        "technology, artificial intelligence, software, hardware, startups, cybersecurity, robotics, internet, chips"),
    TopicDefinition("Health",
        "health, medicine, disease, pandemic, hospital, pharmaceutical, mental health, vaccine, treatment, doctors"),
    TopicDefinition("Science",
        "science, research, physics, climate, space, biology, discovery, study, experiment, innovation"),
    TopicDefinition("Environment",
        "environment, climate change, emissions, sustainability, pollution, renewable energy, ecology, carbon"),
    TopicDefinition("Sports",
        "sports, football, tennis, olympics, championship, athlete, tournament, match, league, race"),
    TopicDefinition("Culture",
        "culture, arts, music, film, literature, exhibition, festival, theatre, entertainment, media"),
    TopicDefinition("Military & Defense",
        "military, army, war, conflict, weapons, NATO, defense, troops, navy, airforce, missile"),
    TopicDefinition("Crime & Justice",
        "crime, justice, court, police, arrest, trial, prison, law enforcement, murder, fraud, corruption"),
    TopicDefinition("Business",
        "business, company, corporation, merger, acquisition, CEO, stocks, revenue, profit, investment, IPO"),
    TopicDefinition("International Relations",
        "diplomacy, foreign policy, United Nations, sanctions, treaty, summit, ambassador, bilateral, geopolitics"),
    TopicDefinition("Social Issues",
        "immigration, inequality, human rights, poverty, education, housing, discrimination, protests, social policy"),
    TopicDefinition("Energy",
        "energy, oil, gas, nuclear, electricity, power grid, renewables, coal, fuel, pipeline"),
]

TOPIC_LABELS: list[str] = [t.label for t in TOPICS]
TOPIC_DESCRIPTORS: list[str] = [t.descriptor for t in TOPICS]


# ---------------------------------------------------------------------------
# Article text prep
# ---------------------------------------------------------------------------

def _build_input_text(article: ArticleInput, body_char_limit: int = 512) -> str:
    """
    Concatenate title + truncated body.

    Title is weighted more heavily by repeating it — the embedding model
    doesn't have an explicit attention bias mechanism, so duplication is the
    simplest way to boost title signal without fine-tuning.
    """
    title = article.title.strip()
    body_snippet = article.body.strip()[:body_char_limit]
    # title repeated twice → ~2x weight in the embedding
    return f"{title}. {title}. {body_snippet}"


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class TopicClassifierAnalyzer(BaseAnalyzer):
    """
    Multi-label topic classifier.

    Loaded once as a singleton — SentenceTransformer and topic embeddings
    are expensive to initialise and must not be recreated per article.

    Usage:
        classifier = TopicClassifierAnalyzer()   # call once at app startup
        result = await classifier.analyze(article)

    Returns dict keys:
        topics          list[str]   e.g. ["Politics", "International Relations"]
        topic_scores    dict        e.g. {"Politics": 0.61, "Economy": 0.31, ...}
        primary_topic   str         highest-scoring label (convenience field)
    """

    MODEL_NAME: ClassVar[str] = "all-MiniLM-L6-v2"

    def __init__(self, settings: TopicClassifierSettings | None = None) -> None:
        self._settings = settings or get_topic_classifier_settings()
        logger.info("Loading SentenceTransformer model: %s", self._settings.model_name)
        self._model = SentenceTransformer(self._settings.model_name)
        self._topic_embeddings: np.ndarray = self._embed_topics()
        logger.info(
            "Topic embeddings cached — shape %s, topics: %s",
            self._topic_embeddings.shape,
            TOPIC_LABELS,
        )

    # ------------------------------------------------------------------
    # Startup: embed topic descriptors once
    # ------------------------------------------------------------------

    def _embed_topics(self) -> np.ndarray:
        """
        Returns a (num_topics, embedding_dim) numpy array.
        Each row is the L2-normalised embedding of one topic descriptor.
        Normalisation is critical — cosine_similarity on unit vectors is
        just a dot product, which is fast and numerically stable.
        """
        embeddings: np.ndarray = self._model.encode(
            TOPIC_DESCRIPTORS,
            normalize_embeddings=True,   # L2-normalise in-place
            convert_to_numpy=True,       # explicit — avoids Tensor return path
            show_progress_bar=False,
            batch_size=len(TOPIC_DESCRIPTORS),
        )
        return embeddings  # shape: (14, 384)

    # ------------------------------------------------------------------
    # Per-article inference
    # ------------------------------------------------------------------

    def _embed_article(self, article: ArticleInput) -> np.ndarray:
        text = _build_input_text(article, body_char_limit=self._settings.body_char_limit)
        embedding: np.ndarray = self._model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,       # explicit — avoids Tensor return path
            show_progress_bar=False,
        )
        return embedding  # shape: (384,)

    def _classify(self, article_embedding: np.ndarray) -> tuple[list[str], dict[str, float]]:
        """
        Core classification logic.

        Returns:
            assigned_labels  — ordered by score descending
            all_scores       — score for every topic (for API transparency)
        """
        # cosine_similarity expects 2D arrays
        scores: np.ndarray = cosine_similarity(
            article_embedding.reshape(1, -1),
            self._topic_embeddings,
        )[0]  # shape: (num_topics,)

        # Build full score dict (rounded for readability)
        all_scores: dict[str, float] = {
            label: round(float(score), 4)
            for label, score in zip(TOPIC_LABELS, scores)
        }

        top_score = float(scores.max())

        if top_score < self._settings.primary_threshold:
            # No topic confident enough - return empty rather than noise
            logger.debug(
                "No topic above primary threshold (%.3f < %.3f)",
                top_score,
                self._settings.primary_threshold,
            )
            return [], all_scores

        # Multi-label selection:
        #   - score >= secondary threshold
        #   - score >= top_score - drop_margin   (stays close to the best)
        effective_floor = max(
            self._settings.secondary_threshold,
            top_score - self._settings.drop_margin,
        )

        ranked = sorted(
            zip(TOPIC_LABELS, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        assigned_labels: list[str] = []
        for label, score in ranked:
            if len(assigned_labels) >= self._settings.max_labels:
                break
            if score >= effective_floor:
                # Primary label must exceed the primary threshold.
                if not assigned_labels and score < self._settings.primary_threshold:
                    break
                assigned_labels.append(label)

        return assigned_labels, all_scores

    async def analyze(self, article: ArticleInput) -> dict:
        """
        Returns a partial enrichment dict to be merged by AnalysisPipeline.
        Never raises — logs errors and returns safe fallback values.
        """
        try:
            article_embedding = self._embed_article(article)
            assigned_labels, all_scores = self._classify(article_embedding)

            primary_topic = assigned_labels[0] if assigned_labels else "Uncategorized"

            logger.debug(
                "Article '%s' → topics=%s (primary=%s)",
                article.title[:60],
                assigned_labels,
                primary_topic,
            )

            return {
                "topics": assigned_labels,
                "topic_scores": all_scores,
                "primary_topic": primary_topic,
            }

        except Exception as exc:
            logger.error("TopicClassifierAnalyzer failed for '%s': %s", article.title[:60], exc)
            return {
                "topics": [],
                "topic_scores": {},
                "primary_topic": "Uncategorized",
            }