from __future__ import annotations

from pathlib import Path
from typing import Iterable

from src.benchmarks.adapters import from_query_example
from src.benchmarks.common import SubjectLimiter, include_error_type, metadata_split_matches
from src.benchmark_support.benchmark import BenchmarkExample, BenchmarkTask
from src.benchmark_support.loaders import load_jsonl_examples


class JsonlTask(BenchmarkTask):
    def __init__(
        self,
        *,
        dataset_path: str,
        dataset_format: str | None = None,
        task_name: str = "jsonl",
    ):
        self.dataset_path = str(dataset_path)
        self.dataset_format = dataset_format or "auto"
        self.name = task_name
        self._examples: list[BenchmarkExample] | None = None

    def _load_examples(self) -> list[BenchmarkExample]:
        if self._examples is None:
            query_examples = load_jsonl_examples(self.dataset_path, dataset_format=self.dataset_format)
            self._examples = [from_query_example(example) for example in query_examples]
        return self._examples

    def iter_examples(
        self,
        split: str,
        max_per_subject: int | None = None,
        filter_error_types: set[str] | None = None,
    ) -> Iterable[BenchmarkExample]:
        limiter = SubjectLimiter(max_per_subject)
        for example in self._load_examples():
            error_type = str(example.meta.get("error_type", "") or "").strip()
            if not include_error_type(error_type, filter_error_types):
                continue
            if not metadata_split_matches(example.meta, split):
                continue
            if not limiter.allow(example.subject):
                continue

            yield example

    @property
    def path(self) -> Path:
        return Path(self.dataset_path)
