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

@dataclass(frozen=True)
class TopicDefinition:
    label: str
    descriptor: str


TOPICS: list[TopicDefinition] = [
    TopicDefinition("Politics",
        "government, elections, parliament, political parties, democracy, legislation, ministers, "
        "senate, congress, voting, ballot, prime minister, president, coalition, opposition, "
        "policy, lawmaking, referendum, campaign, candidate, politician, vote, ballot box"),
    
    TopicDefinition("Economy",
        "economy, GDP, inflation, unemployment, trade, markets, fiscal policy, recession, growth, "
        "budget, interest rates, central bank, currency, exchange rate, taxation, revenue, deficit, "
        "surplus, economic indicators, consumer spending, retail, manufacturing, production"),
    
    TopicDefinition("Technology",
        "technology, artificial intelligence, AI, software, hardware, startups, cybersecurity, "
        "robotics, internet, chips, digital, innovation, tech company, app, platform, data, "
        "machine learning, cloud, computing, smartphone, gadget, semiconductor, processor, "
        "automation, algorithm, programming, developer, code, SaaS, blockchain, crypto"),
    
    TopicDefinition("Health",
        "health, medicine, disease, pandemic, hospital, pharmaceutical, mental health, vaccine, "
        "treatment, doctors, patients, healthcare, clinic, surgery, therapy, diagnosis, symptoms, "
        "illness, medical research, drug, medication, wellness, nutrition, fitness, epidemic"),
    
    TopicDefinition("Science",
        "science, research, physics, climate, space, biology, discovery, study, experiment, "
        "innovation, laboratory, scientist, academic, publication, peer review, theory, hypothesis, "
        "data analysis, findings, breakthrough, astronomy, chemistry, genetics, evolution"),
    
    TopicDefinition("Environment",
        "environment, climate change, emissions, sustainability, pollution, renewable energy, "
        "ecology, carbon, global warming, green energy, solar, wind, fossil fuels, conservation, "
        "biodiversity, deforestation, recycling, waste, natural resources, ecosystem, carbon footprint"),
    
    TopicDefinition("Sports",
        "sports, football, tennis, olympics, championship, athlete, tournament, match, league, "
        "race, team, coach, score, victory, defeat, training, competition, medal, record, "
        "soccer, basketball, hockey, baseball, golf, swimming, athletics, boxing, cycling"),
    
    TopicDefinition("Culture",
        "culture, arts, music, film, literature, exhibition, festival, theatre, entertainment, "
        "media, celebrity, concert, museum, gallery, painting, sculpture, dance, opera, "
        "television, streaming, awards, cinema, actor, director, singer, album, performance"),
    
    TopicDefinition("Military & Defense",
        "military, army, war, conflict, weapons, NATO, defense, troops, navy, airforce, missile, "
        "soldier, general, battlefield, ceasefire, peacekeeping, arms, ammunition, tank, aircraft, "
        "security, intelligence, espionage, veteran, deployment, combat, strategic"),
    
    TopicDefinition("Crime & Justice",
        "crime, justice, court, police, arrest, trial, prison, law enforcement, murder, fraud, "
        "corruption, investigation, detective, prosecutor, judge, verdict, sentence, victim, "
        "witness, evidence, lawsuit, legal, attorney, scandal, bribery, theft, robbery"),
    
    TopicDefinition("Business",
        "business, company, corporation, merger, acquisition, CEO, stocks, revenue, profit, "
        "investment, IPO, earnings, quarterly report, shareholders, board, management, strategy, "
        "market cap, valuation, startup, venture capital, funding, partnership, contract, deal"),
    
    TopicDefinition("International Relations",
        "diplomacy, foreign policy, United Nations, sanctions, treaty, summit, ambassador, "
        "bilateral, geopolitics, international, embassy, consulate, trade agreement, alliance, "
        "multilateral, cooperation, negotiation, delegation, state visit, global relations"),
    
    TopicDefinition("Social Issues",
        "immigration, inequality, human rights, poverty, education, housing, discrimination, "
        "protests, social policy, welfare, unemployment benefits, healthcare access, gender, "
        "LGBTQ, racial justice, civil rights, activism, demonstration, reform, social welfare"),
    
    TopicDefinition("Energy",
        "energy, oil, gas, nuclear, electricity, power grid, renewables, coal, fuel, pipeline, "
        "petroleum, natural gas, LNG, refinery, power plant, energy crisis, consumption, "
        "distribution, transmission, utility, blackouts, energy security, OPEC"),
]

TOPIC_LABELS: list[str] = [t.label for t in TOPICS]
TOPIC_DESCRIPTORS: list[str] = [t.descriptor for t in TOPICS]


# ---------------------------------------------------------------------------
# Article text prep
# ---------------------------------------------------------------------------

def _build_input_text(article: ArticleInput, body_char_limit: int = 512) -> str:
    """
    Concatenate title + truncated body.
    Title is repeated twice to give it ~2x weight in the embedding.
    """
    title = article.title.strip()
    body_snippet = article.body.strip()[:body_char_limit]
    return f"{title}. {title}. {body_snippet}"


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class TopicClassifierAnalyzer(BaseAnalyzer):
    """
    Multi-label topic classifier.

    Loaded once as a singleton — SentenceTransformer and topic embeddings
    are expensive to initialise and must not be recreated per article.

    Classification tiers:
        1. Primary threshold (default 0.25): confident multi-label selection.
        2. Fallback threshold (default 0.15): if nothing clears primary,
           always assign the single best-matching topic. Prevents articles
           from being left with an empty topics array — an empty array is
           worse than a slightly uncertain label for filtering and insights.

    Returns dict keys:
        topics          list[str]   e.g. ["Crime & Justice", "Culture"]
        topic_scores    dict        e.g. {"Politics": 0.18, "Crime & Justice": 0.31, ...}
        primary_topic   str         highest-scoring label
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
        embeddings: np.ndarray = self._model.encode(
            TOPIC_DESCRIPTORS,
            normalize_embeddings=True,
            convert_to_numpy=True,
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
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embedding  # shape: (384,)

    def _classify(self, article_embedding: np.ndarray) -> tuple[list[str], dict[str, float]]:
        """
        Two-tier classification:

        Tier 1 — primary_threshold (0.25):
            Standard multi-label path. Assigns all labels within drop_margin
            of the top score, up to max_labels.

        Tier 2 — fallback_threshold (0.15):
            If nothing clears primary_threshold, assign only the single
            best-matching topic — as long as it clears the fallback floor.
            This prevents celebrity/niche articles from getting topics=[].

        Below fallback_threshold: genuinely ambiguous (boilerplate, ads,
        non-article pages). Returns [] intentionally.
        """
        scores: np.ndarray = cosine_similarity(
            article_embedding.reshape(1, -1),
            self._topic_embeddings,
        )[0]

        all_scores: dict[str, float] = {
            label: round(float(score), 4)
            for label, score in zip(TOPIC_LABELS, scores)
        }

        top_idx: int = int(scores.argmax())
        top_score: float = float(scores[top_idx])
        top_label: str = TOPIC_LABELS[top_idx]

        # --- Tier 1: confident multi-label path ---
        if top_score >= self._settings.primary_threshold:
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
                    assigned_labels.append(label)

            logger.debug(
                "Tier-1 classification: top=%s (%.3f), assigned=%s",
                top_label, top_score, assigned_labels,
            )
            return assigned_labels, all_scores

        # --- Tier 2: fallback — best single topic ---
        if top_score >= self._settings.fallback_threshold:
            logger.debug(
                "Tier-2 fallback: top=%s (%.3f < primary=%.3f), assigning single best",
                top_label, top_score, self._settings.primary_threshold,
            )
            return [top_label], all_scores

        # --- Below all thresholds: genuinely unclassifiable ---
        logger.debug(
            "No topic assigned: top score %.3f below fallback threshold %.3f",
            top_score, self._settings.fallback_threshold,
        )
        return [], all_scores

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