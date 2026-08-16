from fastapi import APIRouter

from src.core.config import get_settings


router = APIRouter(
    tags=["health"]
)


@router.get("/health")
def health():

    settings = get_settings()

    return {
        "status": "ok",
        "service": settings.app_name,
        "environment": settings.environment,
    }