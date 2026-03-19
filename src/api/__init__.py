from fastapi import FastAPI

from src import config
from src.api.routes import router
from src.log import _get_logger, initialize_logging

logger = _get_logger(__name__)
settings = config.get_settings()
initialize_logging(settings.logging_level)

app = FastAPI(
    title="Lakmoos Media Intelligence API",
    version="0.1.0",
    description="Backend for media collection, filtering, analysis and summarization.",
    debug=not settings.prod,
    docs_url="/docs" if not settings.prod else None,
    redoc_url="/redoc" if not settings.prod else None,
    openapi_url="/openapi.json" if not settings.prod else None,
)

app.include_router(router)
