"""
EmbeddingAnalyzer
-----------------
Sentence-embedding strategy that follows BaseAnalyzer so it slots into
AnalysisPipeline alongside sentiment, topic, and summarizer.

The heavy encode() call is synchronous (SentenceTransformer) so it is
offloaded to a thread executor to avoid blocking the event loop.

Pipeline output keys:
    vector  list[float]  384-dim L2-normalised embedding (matches DB schema)
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from src.analyzer.base import ArticleInput, BaseAnalyzer
from src.config import EmbeddingSettings, get_embedding_settings

logger = logging.getLogger(__name__)


class EmbeddingAnalyzer(BaseAnalyzer):
    """Generate L2-normalised sentence embeddings per article.

    Instantiate once at app startup — model load is expensive.
    """

    def __init__(self, settings: EmbeddingSettings | None = None) -> None:
        """Load embedding model and runtime settings once."""
        self._settings = settings or get_embedding_settings()
        logger.info("Loading embedding model: %s", self._settings.model_name)
        self._model = SentenceTransformer(self._settings.model_name)
        logger.info("EmbeddingAnalyzer ready")

    @staticmethod
    def _build_text(article: ArticleInput) -> str:
        """Build the text payload used for embedding generation."""
        parts: list[str] = []
        if article.source_name:
            parts.append(f"Source: {article.source_name}")
        if article.title:
            parts.append(article.title)
        if article.body and article.body != article.title:
            parts.append(article.body)
        return ". ".join(parts)

    def _encode(self, text: str) -> np.ndarray:
        """Encode one text into a normalized embedding vector."""
        return self._model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    async def analyze(self, article: ArticleInput) -> dict:
        """Return article embedding payload for pipeline enrichment."""
        try:
            text = self._build_text(article)
            loop = asyncio.get_event_loop()
            embedding: np.ndarray = await loop.run_in_executor(None, self._encode, text)
            return {"vector": embedding.tolist()}
        except Exception as exc:
            logger.error("EmbeddingAnalyzer failed for '%s': %s", article.title[:60], exc)
            return {}