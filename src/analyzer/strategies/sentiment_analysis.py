"""
SentimentAnalyzer
------------------
Sentiment classification for news articles.

Strategy:
  1. Load cardiffnlp/twitter-roberta-base-sentiment-latest once at startup
  2. Per article, run inference on title + first 512 tokens of body
  3. Return label (positive/negative/neutral) + signed score for filtering/stats

Model: cardiffnlp/twitter-roberta-base-sentiment-latest
    - ~500MB, English, fine-tuned on 124M tweets; generalises well to news
  - 3-class softmax: positive / negative / neutral
  - ~150ms/article on CPU

Why this model over alternatives:
  - VADER: rule-based, misses context ("not good" scores positive)
  - TextBlob: too naive for political/economic language
  - distilbert-sst2: binary only (no neutral), trained on movie reviews
  - RoBERTa-cardiffnlp: fine-tuned for short informal text, transfers well
    to news headlines which share similar brevity and directness

Dependencies:
  pip install transformers torch scipy
"""

from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.analyzer.base import ArticleInput, BaseAnalyzer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Model's native label order. Do not change. It matches model config.
# Verified from: https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest
RAW_LABELS = ["negative", "neutral", "positive"]

# Signed score multipliers. Gives a single float useful for sorting/stats.
# negative => [-1.0, 0.0), neutral => 0.0, positive => (0.0, 1.0]
SCORE_SIGN: dict[str, float] = {
    "negative": -1.0,
    "neutral":   0.0,
    "positive":  1.0,
}

# Max tokens the model accepts. RoBERTa hard limit is 514.
# We use 512 to leave room for special tokens [CLS] and [SEP]
MAX_TOKENS = 512

# Confidence threshold below which we fall back to "neutral"
# Prevents noisy confident-but-wrong predictions on dry factual text
MIN_CONFIDENCE = 0.50


# ---------------------------------------------------------------------------
# Text preparation
# ---------------------------------------------------------------------------

def _build_input_text(article: ArticleInput) -> str:
    """
    Title carries the strongest sentiment signal in news articles.
    editors write headlines to provoke a reaction. We weight it by
    prepending it twice, same rationale as TopicClassifierAnalyzer.

    Body is included for context but truncation is handled by the
    tokenizer (via truncation=True) not here. This avoids char-vs-token
    mismatch on unicode-heavy translated text.
    """
    title = article.title.strip()
    body = article.body.strip()
    return f"{title}. {title}. {body}"


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class SentimentAnalyzer(BaseAnalyzer):
    """
    Sentiment analyzer returning a 3-class label + signed confidence score.

    Instantiate once at app startup. Model and tokenizer are heavy.

    Pipeline output keys:
        sentiment           str    "positive" | "negative" | "neutral"
        sentiment_score     float  signed score in [-1.0, 1.0]
                                   e.g. -0.82 (strongly negative)
                                        +0.61 (moderately positive)
                                         0.0  (neutral or low confidence)
        sentiment_raw       dict   raw per-class probabilities, for debugging
                                   {"negative": 0.81, "neutral": 0.14, "positive": 0.05}
    """

    MODEL_NAME: ClassVar[str] = MODEL_NAME

    def __init__(self) -> None:
        logger.info("Loading sentiment model: %s", self.MODEL_NAME)
        self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
        self._model.eval()  # disable dropout; we run inference only
        logger.info("Sentiment model ready")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        """
        Core inference. Returns (label, signed_score, raw_probs).

        Tokenizer truncation handles the MAX_TOKENS limit. This is safer than
        slicing raw text because RoBERTa uses byte-pair encoding where
        one unicode character can be multiple tokens.
        """
        import torch

        encoded = self._tokenizer(
            text,
            return_tensors="pt",       # PyTorch tensors
            truncation=True,
            max_length=MAX_TOKENS,
            padding=False,
        )

        with torch.no_grad():
            logits = self._model(**encoded).logits  # shape: (1, 3)

        # softmax over logits gives class probabilities
        probs: np.ndarray = softmax(logits[0].numpy())  # shape: (3,)

        raw_probs: dict[str, float] = {
            label: round(float(prob), 4)
            for label, prob in zip(RAW_LABELS, probs)
        }

        top_idx: int = int(probs.argmax())
        top_label: str = RAW_LABELS[top_idx]
        top_prob: float = float(probs[top_idx])

        # Low confidence falls back to neutral rather than emitting a noisy label.
        # Common for dry Reuters-style factual reporting
        if top_prob < MIN_CONFIDENCE:
            return "neutral", 0.0, raw_probs

        # Signed score: multiply confidence by direction
        # Example: negative with 0.82 confidence => -0.82
        signed_score = round(SCORE_SIGN[top_label] * top_prob, 4)

        return top_label, signed_score, raw_probs

    # ------------------------------------------------------------------
    # BaseAnalyzer interface
    # ------------------------------------------------------------------

    async def analyze(self, article: ArticleInput) -> dict:
        """
        Returns partial enrichment dict merged by AnalysisPipeline.
        Never raises. Logs and returns neutral fallback on any error.
        """
        try:
            text = _build_input_text(article)
            label, signed_score, raw_probs = self._predict(text)

            logger.debug(
                "Sentiment '%s': %s (%.3f) raw=%s",
                article.title[:60],
                label,
                signed_score,
                raw_probs,
            )

            return {
                "sentiment": label,
                "sentiment_score": signed_score,
                "sentiment_raw": raw_probs,
            }

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "SentimentAnalyzer failed for '%s': %s",
                article.title[:60],
                exc,
            )
            return {
                "sentiment": "neutral",
                "sentiment_score": 0.0,
                "sentiment_raw": {},
            }
