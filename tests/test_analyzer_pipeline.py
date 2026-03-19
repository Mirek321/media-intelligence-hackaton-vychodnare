import asyncio

from src.analyzer.base import ArticleInput, BaseAnalyzer
from src.analyzer.pipeline import AnalysisPipeline


class StaticAnalyzer(BaseAnalyzer):
    def __init__(self, payload: dict):
        self.payload = payload

    async def analyze(self, article: ArticleInput) -> dict:
        return self.payload


class FailingAnalyzer(BaseAnalyzer):
    async def analyze(self, article: ArticleInput) -> dict:
        raise RuntimeError("boom")


def _sample_article() -> ArticleInput:
    return ArticleInput(
        url_hash="a1",
        title="Title",
        body="Body",
        source_name="src",
        country="CZ",
    )


def test_pipeline_empty_strategies_returns_empty_dict() -> None:
    pipeline = AnalysisPipeline(strategies=[])

    result = asyncio.run(pipeline.run(_sample_article()))

    assert result == {}


def test_pipeline_merges_multiple_strategy_outputs() -> None:
    pipeline = AnalysisPipeline(
        strategies=[
            StaticAnalyzer({"topics": ["Politics"]}),
            StaticAnalyzer({"sentiment": "neutral"}),
        ]
    )

    result = asyncio.run(pipeline.run(_sample_article()))

    assert result == {"topics": ["Politics"], "sentiment": "neutral"}


def test_pipeline_continues_when_strategy_fails() -> None:
    pipeline = AnalysisPipeline(
        strategies=[
            StaticAnalyzer({"topics": ["Economy"]}),
            FailingAnalyzer(),
            StaticAnalyzer({"primary_topic": "Economy"}),
        ]
    )

    result = asyncio.run(pipeline.run(_sample_article()))

    assert result["topics"] == ["Economy"]
    assert result["primary_topic"] == "Economy"
