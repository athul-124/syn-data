"""Preview endpoint for quick synthetic samples."""
from __future__ import annotations

import os
from typing import Any, Dict

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from ..dependencies import enforce_api_rate_limit, get_settings
from ..services.generation import simple_synthetic_tabular

router = APIRouter(prefix="/preview", tags=["preview"])


@router.post("")
async def generate_preview(
    payload: Dict[str, Any],
    _: None = Depends(enforce_api_rate_limit),
    settings=Depends(get_settings),
):
    """Generate a small preview of synthetic data."""
    file_id = payload.get("file_id")
    if not file_id:
        raise HTTPException(status_code=400, detail="file_id is required")

    n_rows = min(int(payload.get("n_rows", 10)), 50)

    upload_dir = settings.upload_dir
    if not os.path.exists(upload_dir):
        raise HTTPException(status_code=404, detail="No uploads found")

    upload_files = [
        filename for filename in os.listdir(upload_dir) if filename.startswith(file_id)
    ]
    if not upload_files:
        raise HTTPException(status_code=404, detail="File not found")

    file_path = os.path.join(upload_dir, upload_files[0])
    df = pd.read_csv(file_path)
    synth = simple_synthetic_tabular(df, n_rows)

    return JSONResponse(
        {
            "success": True,
            "preview_data": synth.to_dict("records"),
            "original_sample": df.head(n_rows).to_dict("records"),
        }
    )
