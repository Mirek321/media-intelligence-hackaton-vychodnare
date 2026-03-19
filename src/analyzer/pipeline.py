import logging
from src.analyzer.base import ArticleInput, BaseAnalyzer

logger = logging.getLogger(__name__)

class AnalysisPipeline:
    """Runs all strategies in order and merges their output.

    Usage:
        pipeline = AnalysisPipeline(strategies=[
        ])
        enrichment = await pipeline.run(article)
    """

    def __init__(self, strategies: list[BaseAnalyzer]):
        self.strategies = strategies

    async def run(self, article: ArticleInput) -> dict:
        """Run all strategies on one article.
        If a strategy fails, logs the error and continues - never crashes the pipeline."""
        result: dict = {}

        for strategy in self.strategies:
            strategy_name = strategy.__class__.__name__
            try:
                partial = await strategy.analyze(article)
                result.update(partial)
                logger.debug("%s completed for %s", strategy_name, article.url_hash)
            except Exception as exc:
                logger.error("%s failed for %s: %s", strategy_name, article.url_hash, exc)
                # continue with other strategies

        return result