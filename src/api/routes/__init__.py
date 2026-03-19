from fastapi import APIRouter

from src.api.routes.core import router as core_router
from src.api.routes.media import router as media_router

router = APIRouter()
router.include_router(core_router)
router.include_router(media_router)
