"""Static asset mounting helpers."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

FRONTEND_BUILD_PATH = Path(__file__).resolve().parents[2] / "frontend" / "build"


def mount_static_assets(app: FastAPI) -> None:
    """Mount the React build if it has been generated."""
    if FRONTEND_BUILD_PATH.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_BUILD_PATH / "static"), html=True),
            name="static",
        )


def has_frontend_build() -> bool:
    """Return ``True`` if the React build output is available."""
    return FRONTEND_BUILD_PATH.exists()
