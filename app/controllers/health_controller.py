"""
Health check controller.
Provides status information about the application and its dependencies.
"""

import httpx
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.dependencies import get_config, get_db
from app.schemas.common import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns the health status of the application and its dependencies.",
)
async def health_check(
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_config),
) -> HealthResponse:
    """Check app health including OpenAI and database connectivity."""

    db_status = "healthy"
    try:
        await db.execute(text("SELECT 1"))
    except Exception:
        db_status = "unhealthy"

    openai_status = "not_configured"
    if settings.openai_configured:
        openai_status = "healthy"
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
                )
                if resp.status_code != 200:
                    openai_status = "unhealthy"
        except Exception:
            openai_status = "unreachable"

    overall = "healthy"
    if db_status != "healthy" or openai_status not in ("healthy", "not_configured"):
        overall = "degraded"
    if openai_status == "not_configured":
        overall = "degraded"

    return HealthResponse(
        status=overall,
        app_name=settings.APP_NAME,
        openai_status=openai_status,
        database_status=db_status,
    )
