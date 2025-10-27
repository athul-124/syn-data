"""Router registration helpers."""
from __future__ import annotations

from fastapi import FastAPI

from . import frontend, generation, health, preview, tasks, upload

__all__ = ["register_routers"]


def register_routers(app: FastAPI) -> None:
    """Attach all API routers to the FastAPI application."""
    app.include_router(health.router)
    app.include_router(upload.router)
    app.include_router(preview.router)
    app.include_router(generation.router)
    app.include_router(tasks.router)
    app.include_router(tasks.download_router)
    app.include_router(tasks.debug_router)
    app.include_router(frontend.router)
