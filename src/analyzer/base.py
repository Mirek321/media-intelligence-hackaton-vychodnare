from abc import ABC, abstractmethod
from pydantic import BaseModel


class ArticleInput(BaseModel):
    """Minimal article shape the analyzer needs.
    Decoupled from MongoDB schema - pipeline maps db document to this."""
    url_hash: str
    title: str
    body: str
    source_name: str
    country: str


class BaseAnalyzer(ABC):
    """Every strategy implements this interface.
    Returns a dict that gets merged into enrichment fields."""

    @abstractmethod
    async def analyze(self, article: ArticleInput) -> dict:
        """Analyze one article and return partial enrichment dict.
        """
        ...