"""Health check endpoints."""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends

from ..dependencies import enforce_api_rate_limit, get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(
    _: None = Depends(enforce_api_rate_limit),
    settings=Depends(get_settings),
):
    """Health check endpoint with rate limiting."""
    return {
        "status": "healthy",
        "timestamp": pd.Timestamp.now().isoformat(),
        "version": settings.app_version,
        "message": "Backend is running successfully",
    }
