from __future__ import annotations

import os

from src.benchmarks.jsonl_task import JsonlTask


class HLETask(JsonlTask):
    name = "hle"

    def __init__(
        self,
        *,
        dataset_path: str | None = None,
        dataset_format: str | None = None,
    ):
        resolved_path = dataset_path or os.environ.get("HLE_DATASET_PATH")
        if not resolved_path:
            raise ValueError("task=hle requires --dataset_path or HLE_DATASET_PATH")
        super().__init__(
            dataset_path=resolved_path,
            dataset_format=dataset_format or "hle",
            task_name=self.name,
        )
