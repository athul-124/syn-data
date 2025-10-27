"""Task management, download, and debug endpoints."""
from __future__ import annotations

import os
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from ..dependencies import enforce_api_rate_limit, get_settings, get_task_manager

__all__ = ["router", "download_router", "debug_router"]

# Routers for different task-related domains
router = APIRouter(prefix="/tasks", tags=["tasks"])
download_router = APIRouter(prefix="/download", tags=["download"])
debug_router = APIRouter(prefix="/debug", tags=["debug"])


@router.get("")
async def get_all_tasks(
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
) -> List[Dict[str, Any]]:
    """Get all generation tasks from the database."""
    tasks = task_manager.get_all_tasks()
    result: List[Dict[str, Any]] = []
    for task in tasks:
        metrics = task.metrics or {}
        result.append(
            {
                "task_id": task.task_id,
                "id": task.task_id,
                "status": task.status,
                "progress": task.progress,
                "created_at": task.created_at.isoformat(),
                "completed_at": task.completed_at.isoformat() if task.completed_at else "",
                "error": task.error_message,
                "output_file": metrics.get("output_file"),
                "quality_report": metrics.get("quality_report"),
            }
        )
    return result


@router.get("/{task_id}")
async def get_task_status(
    task_id: str,
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
) -> Dict[str, Any]:
    """Get status of a specific task."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    metrics = task.metrics or {}
    return {
        "task_id": task.task_id,
        "id": task.task_id,
        "status": task.status,
        "progress": task.progress,
        "created_at": task.created_at.isoformat(),
        "completed_at": task.completed_at.isoformat() if task.completed_at else "",
        "error": task.error_message,
        "output_file": metrics.get("output_file"),
        "quality_report": metrics.get("quality_report"),
    }


@router.get("/{task_id}/status")
async def get_task_status_with_suffix(
    task_id: str,
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
) -> Dict[str, Any]:
    """Get status of a specific task with the /status suffix."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    metrics = task.metrics or {}
    return {
        "task_id": task_id,
        "status": task.status,
        "progress": task.progress,
        "created_at": task.created_at.isoformat(),
        "completed_at": task.completed_at.isoformat() if task.completed_at else "",
        "error": task.error_message,
        "output_file": metrics.get("output_file"),
        "quality_report": metrics.get("quality_report"),
    }


@router.delete("/{task_id}")
async def cancel_task(
    task_id: str,
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
) -> Dict[str, str]:
    """Cancel a generation task."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    if task.status in ["pending", "running"]:
        task_manager.update_task_status(task_id, "cancelled")
        return {"message": "Task cancelled successfully"}
    return {"message": "Task cannot be cancelled"}


@download_router.get("/{task_id}")
async def download_file(
    task_id: str,
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
) -> FileResponse:
    """Download the generated synthetic data file."""
    task = task_manager.get_task(task_id)
    if not task or not task.result_path:
        raise HTTPException(status_code=404, detail="Task not found")

    if not os.path.exists(task.result_path):
        raise HTTPException(status_code=404, detail="Output file not found")

    return FileResponse(task.result_path, filename=os.path.basename(task.result_path))


@download_router.get("/report/{task_id}")
async def download_report(
    task_id: str,
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
) -> JSONResponse:
    """Download the quality report for a task."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    metrics = task.metrics or {}
    quality_report = metrics.get("quality_report")
    if not quality_report:
        raise HTTPException(status_code=404, detail="Quality report not found")

    return JSONResponse(content=quality_report)


@debug_router.get("/task/{task_id}")
async def debug_task(
    task_id: str,
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
    settings=Depends(get_settings),
) -> Dict[str, Any]:
    """Debug endpoint to check task status."""
    task = task_manager.get_task(task_id)
    if not task:
        return {"error": "Task not found"}

    upload_dir = settings.upload_dir
    uploads_exist = os.path.exists(upload_dir)
    upload_files = os.listdir(upload_dir) if uploads_exist else []

    return {
        "task": {
            "task_id": task.task_id,
            "status": task.status,
            "progress": task.progress,
            "config": task.config,
            "metrics": task.metrics,
            "result_path": task.result_path,
            "error": task.error_message,
        },
        "uploads_directory_exists": uploads_exist,
        "upload_files": upload_files,
        "functions_available": {
            "enhanced_synthetic_tabular": True,
            "create_quality_report": True,
        },
    }


@debug_router.get("/all-tasks")
async def debug_all_tasks(
    _: None = Depends(enforce_api_rate_limit),
    task_manager=Depends(get_task_manager),
    settings=Depends(get_settings),
) -> Dict[str, Any]:
    """Debug endpoint to list all tasks and basic environment info."""
    upload_dir = settings.upload_dir
    output_dir = settings.output_dir

    try:
        uploads_exist = os.path.exists(upload_dir)
        outputs_exist = os.path.exists(output_dir)
        tasks = task_manager.get_all_tasks()
        return {
            "task_count": len(tasks),
            "tasks": [
                {
                    "task_id": task.task_id,
                    "status": task.status,
                    "progress": task.progress,
                    "result_path": task.result_path,
                    "error": task.error_message,
                }
                for task in tasks
            ],
            "uploads_directory_exists": uploads_exist,
            "outputs_directory_exists": outputs_exist,
            "upload_files": os.listdir(upload_dir) if uploads_exist else [],
            "output_files": os.listdir(output_dir) if outputs_exist else [],
        }
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {"error": str(exc)}
