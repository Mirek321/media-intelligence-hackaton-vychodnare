"""Tests for SummarizerAnalyzer."""

import asyncio
from unittest.mock import patch, MagicMock

import pytest

from src.analyzer.base import ArticleInput
from src.analyzer.strategies import SummarizerAnalyzer


@pytest.fixture(scope="session")
def analyzer() -> SummarizerAnalyzer:
    """Load the analyzer once for all summarizer tests."""
    return SummarizerAnalyzer()


def run_analysis(analyzer: SummarizerAnalyzer, article: ArticleInput) -> dict:
    """Run async analyzer in a sync pytest test."""
    return asyncio.run(analyzer.analyze(article))


@patch("src.analyzer.strategies.summarizer.llm_call")
def test_summary_generation(mock_llm: MagicMock, analyzer: SummarizerAnalyzer) -> None:
    """Test that summarizer calls LLM and returns summary with length."""
    mock_summary = "Czech economy grows at record pace. Unemployment reaches historic low."
    mock_llm.return_value = mock_summary

    article = ArticleInput(
        url_hash="s-001",
        title="Czech economy surpasses expectations with strongest growth in five years",
        body="""The Czech Republic recorded GDP growth of 4.2% in the last quarter,
        significantly beating analyst forecasts of 2.8%. Unemployment fell to a historic
        low of 2.3% as the manufacturing and technology sectors added thousands of new jobs.
        Finance Minister praised the results and raised the full-year growth forecast.
        Consumer confidence is at its highest level since 2019.""",
        source_name="irozhlas",
        country="CZ",
    )

    result = run_analysis(analyzer, article)

    assert "summary" in result
    assert "summary_length" in result
    assert result["summary"] == mock_summary
    assert isinstance(result["summary_length"], int)
    assert result["summary_length"] > 0
    mock_llm.assert_called_once()


@patch("src.analyzer.strategies.summarizer.llm_call")
def test_summary_token_count(mock_llm: MagicMock, analyzer: SummarizerAnalyzer) -> None:
    """Test that token count is reasonable for summary length."""
    mock_summary = "A concise summary."
    mock_llm.return_value = mock_summary

    article = ArticleInput(
        url_hash="s-002",
        title="Short title",
        body="Short body.",
        source_name="reuters",
        country="INT",
    )

    result = run_analysis(analyzer, article)

    assert result["summary"] == mock_summary
    assert result["summary_length"] > 0
    assert result["summary_length"] < 100


@patch("src.analyzer.strategies.summarizer.llm_call")
def test_empty_llm_response(mock_llm: MagicMock, analyzer: SummarizerAnalyzer) -> None:
    """Test graceful handling when LLM returns empty string."""
    mock_llm.return_value = ""

    article = ArticleInput(
        url_hash="s-003",
        title="Title",
        body="Body",
        source_name="source",
        country="CZ",
    )

    result = run_analysis(analyzer, article)

    assert result == {}


@patch("src.analyzer.strategies.summarizer.llm_call")
def test_long_article_truncation(mock_llm: MagicMock, analyzer: SummarizerAnalyzer) -> None:
    """Test that very long articles are truncated before sending to LLM."""
    mock_summary = "Summary of long article."
    mock_llm.return_value = mock_summary

    long_body = "x" * 5000

    article = ArticleInput(
        url_hash="s-004",
        title="Long article",
        body=long_body,
        source_name="reuters",
        country="INT",
    )

    result = run_analysis(analyzer, article)

    assert result["summary"] == mock_summary
    assert "summary_length" in result

    called_messages = mock_llm.call_args[0][0]
    user_message_content = called_messages[1]["content"]
    assert len(user_message_content) < len(long_body)


@patch("src.analyzer.strategies.summarizer.llm_call")
def test_missing_title_fallback(
    mock_llm: MagicMock,
    analyzer: SummarizerAnalyzer,
) -> None:
    """Test graceful handling when article has no title."""
    mock_summary = "Summary with no title."
    mock_llm.return_value = mock_summary

    article = ArticleInput(
        url_hash="s-005",
        title="",
        body="Article body.",
        source_name="reuters",
        country="DE",
    )

    result = run_analysis(analyzer, article)

    assert result["summary"] == mock_summary
    assert result["summary_length"] > 0
    mock_llm.assert_called_once()


@patch("src.analyzer.strategies.summarizer.llm_call")
def test_analyzer_error_handling(
    mock_llm: MagicMock,
    analyzer: SummarizerAnalyzer,
) -> None:
    """Test that analyzer returns empty dict on LLM exception."""
    mock_llm.side_effect = Exception("LLM connection error")

    article = ArticleInput(
        url_hash="s-006",
        title="Title",
        body="Body",
        source_name="reuters",
        country="INT",
    )

    result = run_analysis(analyzer, article)

    assert result == {}
