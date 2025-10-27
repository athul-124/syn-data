"""Shared dependencies for the SynData FastAPI application."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Generator

from fastapi import Request

from config import Settings, settings
from models import FileManager, TaskManager, get_db
from rate_limiter import api_rate_limit, generation_rate_limit, upload_rate_limit

__all__ = [
    "get_settings",
    "get_task_manager",
    "get_file_manager",
    "get_executor",
    "shutdown_executor",
    "get_db_session",
    "enforce_api_rate_limit",
    "enforce_generation_rate_limit",
    "enforce_upload_rate_limit",
]

_executor: ThreadPoolExecutor | None = None
_task_manager: TaskManager | None = None
_file_manager: FileManager | None = None


def get_settings() -> Settings:
    """Provide application settings instance."""
    return settings


def get_task_manager() -> TaskManager:
    """Return a singleton ``TaskManager`` instance."""
    global _task_manager
    if _task_manager is None:
        _task_manager = TaskManager()
    return _task_manager


def get_file_manager() -> FileManager:
    """Return a singleton ``FileManager`` instance."""
    global _file_manager
    if _file_manager is None:
        _file_manager = FileManager()
    return _file_manager


def get_executor() -> ThreadPoolExecutor:
    """Return a shared thread pool for CPU-bound workloads."""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=settings.max_workers)
    return _executor


def shutdown_executor() -> None:
    """Shut down the shared thread pool when the application stops."""
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False)
        _executor = None


def get_db_session() -> Generator:
    """Expose a database session dependency wrapper."""
    yield from get_db()


async def enforce_upload_rate_limit(request: Request) -> None:
    """Apply the stricter upload rate limiter."""
    await upload_rate_limit(request)


async def enforce_generation_rate_limit(request: Request) -> None:
    """Apply the generation rate limiter."""
    await generation_rate_limit(request)


async def enforce_api_rate_limit(request: Request) -> None:
    """Apply the default API rate limiter."""
    await api_rate_limit(request)
