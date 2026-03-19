from fastapi import FastAPI, Query
from starlette.responses import RedirectResponse

from src import config
from src.api.models import (
    HealthResponse,
    MediaSummaryRequest,
    MediaSummaryResponse,
    SourcesResponse,
)
from src.log import _get_logger, initialize_logging

logger = _get_logger(__name__)
settings = config.get_settings()
initialize_logging(settings.log_level)

app = FastAPI(
    title="Lakmoos Media Intelligence API",
    version="0.1.0",
    description="Backend for media collection, filtering, analysis and summarization.",
    debug=not settings.is_production,
    docs_url="/docs" if not settings.is_production else None,
    redoc_url="/redoc" if not settings.is_production else None,
    openapi_url="/openapi.json" if not settings.is_production else None,
)


@app.get("/", tags=["Core"])
async def docs_redirect():
    """Serve a stable root endpoint for production and docs redirect for development."""
    if settings.is_production:
        return {"status": "ok", "service": "Lakmoos Media Intelligence API"}
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health() -> HealthResponse:
    """Simple healthcheck

    Returns:
        Dict[str, str]: Health status
    """
    logger.info("Health check endpoint called")
    return HealthResponse(status="ok")


@app.get("/v1/sources")
async def get_sources() -> SourcesResponse:
    """Gets all available media sources, can sort or list how you see fit

    Returns:
        Dict[str, object]: List of sources or other relevant information about the sources
    """
    return SourcesResponse(sources="Example 1, Example 2, Example 3")


@app.get("/v1/media/summary")
async def get_media_summary(
    topic: str = Query(default="all", description="Topic name or 'all'."),
    country: str = Query(
        default="all", description="Country code (CZ, DE, GLOBAL) or 'all'."
    ),
    source: str = Query(default="all", description="Source slug or 'all'."),
    limit: int = Query(default=30, ge=1, le=100),
) -> MediaSummaryResponse:
    """Gets the concrete media summary by country/topic/source. Can be designed how you want, can be in multiple endpoints even

    Args:
        topic (str, optional): Media topic name or 'all'. Defaults to Query(default="all", description="Topic name or 'all'.").
        country (str, optional): Country code (CZ, DE, GLOBAL) or 'all'. Defaults to Query( default="all", description="Country code (CZ, DE, GLOBAL) or 'all'." ).
        source (str, optional): Source slug or 'all'. Defaults to Query(default="all", description="Source slug or 'all'.").
        limit (int, optional): Number of media items to return. Defaults to Query(default=30, ge=1, le=100).

    Returns:
        Dict[str, object]: Media summary data, can be designed as you see fit, can include list of media items with title, summary, sentiment, etc.
    """
    request = MediaSummaryRequest(
        topic=topic,
        country=country,
        source=source,
        limit=limit,
    )
    return MediaSummaryResponse(**request.model_dump())
