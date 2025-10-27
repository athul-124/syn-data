"""File upload endpoints."""
from __future__ import annotations

import os
import re
import uuid
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from config import get_max_file_size_bytes, is_allowed_file_type
from ..dependencies import (
    enforce_upload_rate_limit,
    get_file_manager,
    get_settings,
)

router = APIRouter(prefix="/upload", tags=["upload"])


@router.post("")
async def upload_file(
    file: UploadFile = File(...),
    _: None = Depends(enforce_upload_rate_limit),
    settings=Depends(get_settings),
    file_manager=Depends(get_file_manager),
) -> dict[str, Any]:
    """Upload CSV file for processing with enhanced security validation."""
    file_path: str | None = None

    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")

        content_type = file.content_type or "text/csv"
        if not is_allowed_file_type(content_type) and not file.filename.endswith(".csv"):
            allowed = ", ".join(settings.allowed_file_types)
            raise HTTPException(
                status_code=400,
                detail=f"File type not allowed. Supported types: {allowed}",
            )

        content = await file.read()
        max_size = get_max_file_size_bytes()
        if len(content) > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {settings.max_file_size_mb}MB",
            )

        if not re.match(r"^[a-zA-Z0-9._-]+\.csv$", file.filename):
            raise HTTPException(
                status_code=400,
                detail="Invalid filename. Only alphanumeric characters, dots, hyphens and underscores allowed",
            )

        file_id = str(uuid.uuid4())[:8]
        stored_filename = f"{file_id}_{file.filename}"
        file_path = os.path.join(settings.upload_dir, stored_filename)
        os.makedirs(settings.upload_dir, exist_ok=True)

        with open(file_path, "wb") as destination:
            destination.write(content)

        try:
            df = pd.read_csv(file_path)
        except pd.errors.EmptyDataError as exc:
            raise HTTPException(status_code=400, detail="Invalid CSV file or empty data") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

        if len(df) == 0:
            raise HTTPException(status_code=400, detail="CSV file is empty")
        if len(df) > settings.max_synthetic_rows:
            raise HTTPException(
                status_code=413,
                detail=f"Dataset too large. Maximum {settings.max_synthetic_rows} rows allowed",
            )

        file_record = file_manager.register_upload(
            filename=stored_filename,
            original_filename=file.filename,
            file_path=file_path,
            file_size=len(content),
            content_type=content_type,
            columns=list(df.columns),
            rows_count=len(df),
        )

        return {
            "file_id": file_id,
            "filename": file.filename,
            "rows": len(df),
            "columns": list(df.columns),
            "size": len(content),
            "message": "File uploaded and registered successfully",
            "database_id": str(file_record.id),
        }

    except HTTPException:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        raise
    except Exception as exc:  # pragma: no cover - defensive fallback
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")
