"""Routes for serving the frontend build or API root."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..core.static import FRONTEND_BUILD_PATH, has_frontend_build

router = APIRouter(tags=["frontend"])

_API_PATH_PREFIXES = (
    "api/",
    "upload",
    "preview",
    "generate-async",
    "generate-synthetic",
    "tasks",
    "download",
    "health",
    "docs",
    "openapi.json",
)


@router.get("/")
async def root():
    """Serve the SPA root when available, otherwise return API metadata."""
    if has_frontend_build():
        return FileResponse(str(FRONTEND_BUILD_PATH / "index.html"))

    return {"message": "SynData API", "docs": "/docs", "health": "/health"}


@router.get("/{full_path:path}")
async def serve_react_app(full_path: str):
    """Serve the React app for all non-API routes."""
    if not has_frontend_build():
        raise HTTPException(status_code=404, detail="Not found")

    if full_path.startswith(_API_PATH_PREFIXES):
        raise HTTPException(status_code=404, detail="API endpoint not found")

    return FileResponse(str(FRONTEND_BUILD_PATH / "index.html"))
