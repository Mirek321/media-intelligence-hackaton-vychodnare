from fastapi import FastAPI

from src import config
from src.api.routes import router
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

app.include_router(router)