"""Background task helpers for synthetic data generation."""
from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from config import Settings
from models import TaskManager

from .generation import create_quality_report, enhanced_synthetic_tabular


async def run_generation_task(
    task_manager: TaskManager,
    settings: Settings,
    task_id: str,
    executor: ThreadPoolExecutor,
) -> None:
    """Execute a generation task in the background."""
    try:
        task_manager.update_task_status(task_id, "running", progress=10)
        task = task_manager.get_task(task_id)
        if not task:
            print(f"❌ Task {task_id} not found in database")
            return

        file_path = task.config.get("file_path") if task.config else None
        if not file_path or not os.path.exists(file_path):
            raise FileNotFoundError(f"File path missing for task {task_id}")

        print(f"🚀 Starting enhanced generation task {task_id}")
        df = pd.read_csv(file_path)
        print(f"📊 Loaded dataset: {df.shape}")
        task_manager.update_task_status(task_id, "running", progress=30)

        loop = asyncio.get_event_loop()
        synth = await loop.run_in_executor(executor, enhanced_synthetic_tabular, df, task.n_rows)
        task_manager.update_task_status(task_id, "running", progress=70)

        quality_report = create_quality_report(df, synth, task.target_column)
        task_manager.update_task_status(task_id, "running", progress=90)

        from backend.chart_utils import cleanup_temp_charts, save_charts_to_base64

        if "visual_comparisons" in quality_report:
            quality_report["visual_comparisons"] = save_charts_to_base64(
                quality_report["visual_comparisons"]
            )
            cleanup_temp_charts()

        output_filename = f"synthetic_{task_id}.csv"
        output_path = os.path.join(settings.output_dir, output_filename)
        os.makedirs(settings.output_dir, exist_ok=True)
        synth.to_csv(output_path, index=False)

        task_manager.update_task_status(
            task_id=task_id,
            status="completed",
            progress=100,
            result_path=output_path,
            metrics={
                "output_file": output_filename,
                "quality_report": quality_report,
                "rows_generated": len(synth),
                "columns_count": len(synth.columns),
            },
        )
        print(f"✅ Enhanced generation task {task_id} completed successfully!")

    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"❌ Generation task {task_id} failed: {exc}")
        import traceback

        traceback.print_exc()
        task_manager.update_task_status(
            task_id=task_id,
            status="failed",
            error_message=str(exc),
        )

        try:
            from backend.chart_utils import cleanup_temp_charts

            cleanup_temp_charts()
        except Exception:
            pass
