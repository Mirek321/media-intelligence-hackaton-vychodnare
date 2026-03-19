from fastapi import APIRouter, Query

from src.api.models import (
    MediaSummaryRequest,
    MediaSummaryResponse,
    SourcesResponse,
)

router = APIRouter()


@router.get("/v1/sources")
async def get_sources() -> SourcesResponse:
    """Gets all available media sources."""
    return SourcesResponse(sources="Example 1, Example 2, Example 3")


@router.get("/v1/media/summary")
async def get_media_summary(
    topic: str = Query(default="all", description="Topic name or 'all'."),
    country: str = Query(
        default="all", description="Country code (CZ, DE, GLOBAL) or 'all'."
    ),
    source: str = Query(default="all", description="Source slug or 'all'."),
    limit: int = Query(default=30, ge=1, le=100),
) -> MediaSummaryResponse:
    """Gets the concrete media summary by country/topic/source."""
    request = MediaSummaryRequest(
        topic=topic,
        country=country,
        source=source,
        limit=limit,
    )
    return MediaSummaryResponse(**request.model_dump())
