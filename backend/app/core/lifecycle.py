"""Application lifecycle hooks."""
from __future__ import annotations

from fastapi import FastAPI

from config import validate_config
from models import init_db

from ..dependencies import get_task_manager, shutdown_executor


def register_lifecycle_events(app: FastAPI) -> None:
    """Register startup and shutdown handlers."""

    @app.on_event("startup")
    async def on_startup() -> None:  # pragma: no cover - integration behaviour
        validate_config()
        init_db()
        # Touch singleton dependencies so they are ready when the first request arrives
        get_task_manager()

    @app.on_event("shutdown")
    async def on_shutdown() -> None:  # pragma: no cover - integration behaviour
        shutdown_executor()
