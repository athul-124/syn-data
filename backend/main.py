"""FastAPI application entry point for SynData."""
from __future__ import annotations

from fastapi import FastAPI

from config import settings
from .app.api import register_routers
from .app.core.exceptions import register_exception_handlers
from .app.core.lifecycle import register_lifecycle_events
from .app.core.middleware import configure_middleware
from .app.core.static import mount_static_assets
from .app.services.generation import create_quality_report, enhanced_synthetic_tabular

__all__ = ["create_app", "app", "enhanced_synthetic_tabular", "create_quality_report"]


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(title=settings.app_name, version=settings.app_version)

    configure_middleware(app)
    register_exception_handlers(app)
    register_lifecycle_events(app)
    mount_static_assets(app)
    register_routers(app)

    return app


app = create_app()
