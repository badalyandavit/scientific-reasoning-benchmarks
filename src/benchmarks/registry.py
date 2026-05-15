from __future__ import annotations

from src.benchmark_support.benchmark import BenchmarkTask


def get_task(
    task_name: str,
    *,
    dataset_path: str | None = None,
    dataset_format: str | None = None,
) -> BenchmarkTask:
    name = task_name.strip().lower()
    if name == "mmlu_redux":
        if dataset_path:
            from src.benchmarks.jsonl_task import JsonlTask

            return JsonlTask(
                dataset_path=dataset_path,
                dataset_format=dataset_format or "mmlu_redux",
                task_name="mmlu_redux",
            )

        from src.benchmarks.mmlu_redux import MMLUReduxTask

        return MMLUReduxTask()
    if name == "gpqa":
        from src.benchmarks.gpqa import GPQATask

        return GPQATask()
    if name == "jsonl":
        if not dataset_path:
            raise ValueError("task=jsonl requires --dataset_path")
        from src.benchmarks.jsonl_task import JsonlTask

        return JsonlTask(dataset_path=dataset_path, dataset_format=dataset_format, task_name="jsonl")
    if name == "hle":
        from src.benchmarks.hle import HLETask

        return HLETask(dataset_path=dataset_path, dataset_format=dataset_format)
    raise ValueError(f"Unknown task: {task_name}")
