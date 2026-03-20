"""Tests for SentimentAnalyzer."""

import asyncio

import pytest

from src.analyzer.base import ArticleInput
from src.analyzer.strategies import SentimentAnalyzer


@pytest.fixture(scope="session")
def analyzer() -> SentimentAnalyzer:
    """Load the model once for all sentiment tests."""
    return SentimentAnalyzer()


def run_analysis(analyzer: SentimentAnalyzer, article: ArticleInput) -> dict:
    """Run async analyzer in a sync pytest test."""
    return asyncio.run(analyzer.analyze(article))


def test_clearly_negative_war_conflict(analyzer: SentimentAnalyzer) -> None:
    article = ArticleInput(
        url_hash="s-001",
        title="Dozens killed as missile strikes hit residential district overnight",
        body="""At least 34 civilians were killed and over 100 injured after a series of
        missile strikes targeted a residential neighbourhood in the early hours of Thursday.
        Emergency services are still recovering bodies from the rubble. Aid organisations
        warn the humanitarian situation is deteriorating rapidly with hospitals overwhelmed
        and supplies running critically low.""",
        source_name="reuters",
        country="INT",
    )

    result = run_analysis(analyzer, article)

    assert result["sentiment"] == "negative"
    assert result["sentiment_score"] < 0
    assert "negative" in result["sentiment_raw"]


def test_clearly_positive_economic_recovery(analyzer: SentimentAnalyzer) -> None:
    article = ArticleInput(
        url_hash="s-002",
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

    assert result["sentiment"] == "positive"
    assert result["sentiment_score"] > 0
    assert "positive" in result["sentiment_raw"]


def test_neutral_factual_report(analyzer: SentimentAnalyzer) -> None:
    article = ArticleInput(
        url_hash="s-003",
        title="European Central Bank holds interest rates steady at 3.5 percent",
        body="""The European Central Bank kept its key interest rates unchanged at 3.5%
        on Thursday, in line with market expectations. ECB President said the governing
        council would continue to monitor inflation data before considering any adjustment.
        The next policy meeting is scheduled for June. Analysts remain divided on the
        timing of future rate changes.""",
        source_name="reuters",
        country="INT",
    )

    result = run_analysis(analyzer, article)

    assert result["sentiment"] == "neutral"
    assert result["sentiment_score"] == 0.0
    assert "neutral" in result["sentiment_raw"]


def test_negative_corporate_scandal(analyzer: SentimentAnalyzer) -> None:
    article = ArticleInput(
        url_hash="s-004",
        title="German automaker faces criminal charges over decade-long emissions fraud",
        body="""Prosecutors have filed criminal charges against three senior executives
        of a major German automobile manufacturer following a five-year investigation
        into systematic manipulation of emissions testing data. The fraud affected
        millions of vehicles across Europe and the US. The company faces fines totalling
        an estimated EUR 4 billion. Share prices fell 8% on the news.""",
        source_name="dw",
        country="DE",
    )

    result = run_analysis(analyzer, article)

    assert result["sentiment"] == "negative"
    assert result["sentiment_score"] < 0


def test_positive_science_breakthrough(analyzer: SentimentAnalyzer) -> None:
    article = ArticleInput(
        url_hash="s-005",
        title="Researchers announce breakthrough cancer treatment with 91% success rate",
        body="""Scientists at a leading European research institute have announced a
        revolutionary new immunotherapy treatment that achieved a 91% remission rate
        in phase-3 trials for a previously untreatable form of lymphoma. Patients
        who received the treatment showed no signs of relapse after 24 months.
        Regulatory approval could come as early as next year, offering hope to
        hundreds of thousands of patients worldwide.""",
        source_name="bbc",
        country="INT",
    )

    result = run_analysis(analyzer, article)

    assert result["sentiment"] == "positive"
    assert result["sentiment_score"] > 0


def test_edge_case_dry_political_procedural(analyzer: SentimentAnalyzer) -> None:
    article = ArticleInput(
        url_hash="s-006",
        title="Bundestag schedules committee vote on infrastructure bill for next Wednesday",
        body="""The German parliament's infrastructure committee has confirmed it will
        hold a vote on the proposed national rail investment bill next Wednesday at 14:00.
        The bill has been in committee review since October. A spokesperson confirmed
        quorum requirements have been met. The vote result will determine whether the
        legislation proceeds to a full parliamentary reading.""",
        source_name="tagesschau",
        country="DE",
    )

    result = run_analysis(analyzer, article)

    assert result["sentiment"] == "neutral"
    assert result["sentiment_score"] == 0.0


def test_error_fallback_to_neutral(monkeypatch: pytest.MonkeyPatch, analyzer: SentimentAnalyzer) -> None:
    article = ArticleInput(
        url_hash="s-err",
        title="Any article",
        body="Any body",
        source_name="test",
        country="TEST",
    )

    def mock_predict(_: str) -> tuple[str, float, dict[str, float]]:
        raise RuntimeError("Model inference failed")

    monkeypatch.setattr(analyzer, "_predict", mock_predict)
    result = run_analysis(analyzer, article)

    assert result["sentiment"] == "neutral"
    assert result["sentiment_score"] == 0.0
    assert result["sentiment_raw"] == {}
