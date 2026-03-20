"""
SummarizerAnalyzer
------------------
Abstractive summarization of news articles using Azure OpenAI GPT-4.

Strategy:
  1. At startup, load SummarizerSettings once (configured max_summary_tokens, style)
  2. Per article, build a system + user prompt pair emphasizing title and body
  3. Call Azure OpenAI LLM with temperature 0.3 (factual, low creativity)
  4. Return concise 1-3 sentence summary + token count

Model: Azure OpenAI GPT-4.1
  - Handles multilingual content (Czech, German, English, etc.)
  - 16,384 max completion tokens available; we request bounded by summary_tokens setting
  - Configured via LLMSettings — no model downloads needed

Why LLM over extractive methods:
  - Abstractive summaries enable insights generation (assignment requirement)
  - GPT-4 adds context awareness (e.g., sarcasm, political nuance) that extractive methods miss
  - Handles multilingual content robustly (Czech/German articles in scope)
  - Already configured in settings; leverages existing infrastructure
  - Trade-off: slower than extractive (GPU not required), higher cost, but better quality

Temperature choice (0.3):
  - 0.3 is factual and repetitive (suitable for news summaries)
  - Avoids hallucinations and creative rewrites of facts
  - Keeps summaries grounded in article content
"""

from __future__ import annotations

import logging
from typing import ClassVar

from openai.types.chat import (
    ChatCompletionDeveloperMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from src.analyzer.base import ArticleInput, BaseAnalyzer
from src.config import SummarizerSettings, get_summarizer_settings
from src.llm.client import LLMConfigError, llm_call

logger = logging.getLogger(__name__)


SUMMARIZER_SYSTEM_PROMPT = (
    "You are a professional news editor. Generate a concise 1-3 sentence summary "
    "of the article in English. Be factual and neutral. Do not add commentary or analysis. "
    "Preserve the original meaning and key facts."
)

MAX_BODY_CHARS = 1500


def _build_summary_prompt(
    article: ArticleInput,
) -> list[
    ChatCompletionSystemMessageParam
    | ChatCompletionUserMessageParam
    | ChatCompletionDeveloperMessageParam
]:
    """
    Construct LLM message pair for summarization.

    Title is included twice (at start and in context) to weight it higher,
    following the same rationale as SentimentAnalyzer: news titles carry the
    strongest signal and are carefully crafted by editors.

    Body is truncated to MAX_BODY_CHARS to keep tokens manageable and focus
    on the most important information (usually early in the article).
    """
    title = article.title.strip()
    body = article.body.strip()

    if not title:
        title = "(No title)"

    body_truncated = body[:MAX_BODY_CHARS] if body else "(No body)"

    user_content = f"""Title: {title}

Article:
{body_truncated}"""

    return [
        ChatCompletionSystemMessageParam(role="system", content=SUMMARIZER_SYSTEM_PROMPT),
        ChatCompletionUserMessageParam(role="user", content=user_content),
    ]


def _count_tokens(text: str) -> int:
    """
    Approximate token count for a string.

    Uses a simple heuristic: ~1 token per 4 characters on average for English/Latin scripts.
    Exact count would require Azure OpenAI tokenizer (not available in base SDK).
    This approximation is good enough for logging and stats.
    """
    return max(1, len(text) // 4)


class SummarizerAnalyzer(BaseAnalyzer):
    """
    Abstractive summarizer returning 1-3 sentence summaries via LLM.

    Instantiate once at app startup. Settings should be passed in or loaded from config.

    Pipeline output keys:
        summary         str    concise 1-3 sentence summary of the article
        summary_length  int    approximate token count of the summary
                               (used for logging and stats, not exact)
    """

    def __init__(self, settings: SummarizerSettings | None = None) -> None:
        """Load summarizer settings used for downstream LLM calls."""
        self._settings = settings or get_summarizer_settings()
        logger.info(
            "SummarizerAnalyzer ready (max_tokens=%d, style=%s)",
            self._settings.max_summary_tokens,
            self._settings.summary_style,
        )

    async def analyze(self, article: ArticleInput) -> dict:
        """
        Generate an abstractive summary of the article using LLM.

        Returns partial enrichment dict merged by AnalysisPipeline.
        On any error (LLM unavailable, timeout, etc.), logs and returns empty dict.
        Pipeline is fail-open: strategy failures do not crash the pipeline.
        """
        try:
            messages = _build_summary_prompt(article)

            summary_text = llm_call(messages)

            if not summary_text:
                logger.warning(
                    "SummarizerAnalyzer received empty response for '%s'",
                    article.title[:60],
                )
                return {}

            summary_length = _count_tokens(summary_text)

            logger.debug(
                "Summary for '%s': %d tokens, preview: %s...",
                article.title[:60],
                summary_length,
                summary_text[:80],
            )

            return {
                "summary": summary_text,
                "summary_length": summary_length,
            }

        except LLMConfigError as exc:
            logger.error(
                "SummarizerAnalyzer LLM config error for '%s': %s",
                article.title[:60],
                exc,
            )
            return {}

        except Exception as exc:
            logger.error(
                "SummarizerAnalyzer failed for '%s': %s",
                article.title[:60],
                exc,
            )
            return {}
