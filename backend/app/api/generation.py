"""Synthetic data generation endpoints."""
from __future__ import annotations

import asyncio
import io
import os
import uuid
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse

from ..dependencies import (
    enforce_generation_rate_limit,
    get_executor,
    get_settings,
    get_task_manager,
)
from ..services.generation import create_quality_report, enhanced_synthetic_tabular
from ..services.tasks import run_generation_task

router = APIRouter(tags=["generation"])


@router.post("/generate-async")
async def generate_async_endpoint(
    file_id: str = Form(...),
    n_rows: int = Form(100),
    target_column: str = Form(""),
    _: None = Depends(enforce_generation_rate_limit),
    settings=Depends(get_settings),
    task_manager=Depends(get_task_manager),
    executor=Depends(get_executor),
):
    """Start an asynchronous generation task."""
    upload_dir = settings.upload_dir
    if not os.path.exists(upload_dir):
        raise HTTPException(status_code=404, detail="File not found")

    file_path = None
    for filename in os.listdir(upload_dir):
        if filename.startswith(file_id):
            file_path = os.path.join(upload_dir, filename)
            break

    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    if n_rows > settings.max_synthetic_rows:
        raise HTTPException(
            status_code=400,
            detail=f"Too many rows requested. Maximum: {settings.max_synthetic_rows}",
        )

    task_id = str(uuid.uuid4())[:8]
    config = {
        "file_path": file_path,
        "file_id": file_id,
        "generation_method": "enhanced_ctgan",
    }

    db_task = task_manager.create_task(
        task_id=task_id,
        filename=os.path.basename(file_path),
        n_rows=n_rows,
        target_column=target_column if target_column else None,
        config=config,
    )

    asyncio.create_task(
        run_generation_task(
            task_manager=task_manager,
            settings=settings,
            task_id=task_id,
            executor=executor,
        )
    )

    return {
        "task_id": task_id,
        "id": task_id,
        "file_path": file_path,
        "n_rows": n_rows,
        "target_column": target_column or None,
        "status": "queued",
        "progress": 0,
        "created_at": db_task.created_at.isoformat(),
    }


@router.post("/generate-synthetic")
async def generate_synthetic_endpoint(
    file: UploadFile = File(...),
    rows: int = Form(100),
    target_column: str | None = Form(None),
    _: None = Depends(enforce_generation_rate_limit),
    executor=Depends(get_executor),
):
    """Generate synthetic data from an uploaded CSV and return it as a download."""
    try:
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))

        print(f"📊 Original data shape: {df.shape}")
        print(f"🎯 Target column: {target_column}")

        loop = asyncio.get_event_loop()
        synth = await loop.run_in_executor(executor, enhanced_synthetic_tabular, df, rows)
        create_quality_report(df, synth, target_column)

        output = io.StringIO()
        synth.to_csv(output, index=False)
        csv_content = output.getvalue()

        return StreamingResponse(
            io.BytesIO(csv_content.encode()),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=synthetic_{file.filename}",
            },
        )

    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"❌ Generation failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")
