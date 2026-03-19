from fastapi import APIRouter
from starlette.responses import RedirectResponse

from src.api.models import HealthResponse
from src.log import _get_logger

router = APIRouter()
logger = _get_logger(__name__)


@router.get("/", tags=["Core"])
async def docs_redirect() -> RedirectResponse:
    """Redirect to the docs."""
    return RedirectResponse(url="/docs")


@router.get("/health")
async def health() -> HealthResponse:
    """Simple healthcheck."""
    logger.info("Health check endpoint called")
    return HealthResponse(status="ok")
