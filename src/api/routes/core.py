from fastapi import APIRouter
from starlette.responses import RedirectResponse

from src import config
from src.api.models import HealthResponse
from src.log import _get_logger

router = APIRouter()
logger = _get_logger(__name__)
settings = config.get_settings()


@router.get("/", tags=["Core"])
async def docs_redirect():
    """Serve a stable root endpoint for production and docs redirect for development."""
    if settings.is_production:
        return {"status": "ok", "service": "Lakmoos Media Intelligence API"}
    return RedirectResponse(url="/docs")


@router.get("/health")
async def health() -> HealthResponse:
    """Simple healthcheck."""
    logger.info("Health check endpoint called")
    return HealthResponse(status="ok")
