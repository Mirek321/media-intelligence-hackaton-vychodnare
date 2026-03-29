"""
SummarizerAnalyzer
Abstractive summarization of news articles using DeepSeek via translator.py
Strategy:
- Reuse simple_query() from src.formatter.translator (no Azure OpenAI dependency)
- Generate summary in CZECH language
- Keep same output format: summary, summary_length
- Handles multilingual content (CZ, SK, DE, EN) automatically
"""
from __future__ import annotations
import logging
from typing import Dict, Any
from src.analyzer.base import ArticleInput, BaseAnalyzer

logger = logging.getLogger(__name__)

SUMMARIZER_SYSTEM_PROMPT = (
    "You are a professional news editor. Generate a concise 1-3 sentence summary "
    "of the article in CZECH language. Be factual and neutral. Do not add commentary or analysis. "
    "Preserve the original meaning and key facts. "
    "IMPORTANT: Output ONLY the summary text, no JSON, no markdown, no extra commentary."
)

MAX_BODY_CHARS = 1500


def _build_summary_prompt(article: ArticleInput) -> str:
    """
    Construct user prompt for summarization.
    Title is weighted higher as it carries the strongest signal.
    Body is truncated to MAX_BODY_CHARS to keep tokens manageable.
    """
    title = article.title.strip()
    body = article.body.strip()

    if not title:
        title = "(No title)"

    body_truncated = body[:MAX_BODY_CHARS] if body else "(No body)"

    # ZJEDNODUŠENÉ - žiadny language parameter
    user_content = f"""TITLE: {title}

ARTICLE:
{body_truncated}

Generate a concise 1-3 sentence summary in CZECH language."""
    
    return user_content


def _count_tokens(text: str) -> int:
    """
    Approximate token count for a string.
    Uses a simple heuristic: ~1 token per 4 characters on average.
    """
    return max(1, len(text) // 4)


class SummarizerAnalyzer(BaseAnalyzer):
    """
    Abstractive summarizer returning 1-3 sentence summaries via DeepSeek.
    
    Pipeline output keys:
        summary         str    concise 1-3 sentence summary in Czech
        summary_length  int    approximate token count of the summary
    """

    def __init__(self) -> None:
        """No settings needed - uses translator.py configuration."""
        logger.info("SummarizerAnalyzer ready (DeepSeek via translator.py)")

    async def analyze(self, article: ArticleInput) -> Dict[str, Any]:
        """
        Generate an abstractive summary of the article using DeepSeek.
        
        Returns partial enrichment dict merged by AnalysisPipeline.
        On any error, logs and returns empty dict (fail-open).
        """
        try:
            # Import z formatter/translator.py
            from src.formatter.translator import simple_query
            
            user_prompt = _build_summary_prompt(article)
            
            summary_text = simple_query(
                prompt=user_prompt,
                system_prompt=SUMMARIZER_SYSTEM_PROMPT
            )

            if not summary_text or not summary_text.strip():
                logger.warning(
                    "SummarizerAnalyzer received empty response for '%s'",
                    article.title[:60],
                )
                return {}

            # Clean up potential markdown or extra whitespace
            summary_text = summary_text.strip()
            summary_text = summary_text.replace("```", "").replace("json", "").strip()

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

        except ImportError as e:
            logger.error("SummarizerAnalyzer import error: %s", e)
            return {}
        except Exception as exc:
            logger.error(
                "SummarizerAnalyzer failed for '%s': %s",
                article.title[:60],
                exc,
            )
            return {}