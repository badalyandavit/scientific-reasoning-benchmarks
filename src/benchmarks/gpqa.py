from __future__ import annotations

from typing import Iterable

from datasets import load_dataset

from src.benchmark_support.choices import DEFAULT_CHOICE_LABELS, choice_index_from_answer
from src.benchmark_support.benchmark import BenchmarkExample, BenchmarkTask
from src.benchmarks.common import SubjectLimiter, include_error_type, normalized_error_type, resolve_dataset_cache_dir


class GPQATask(BenchmarkTask):
    name = "gpqa"

    def __init__(
        self,
        dataset_id: str = "casimiir/gpqa",
        cache_dir: str | None = None,
    ):
        self.dataset_id = dataset_id
        self.cache_dir = resolve_dataset_cache_dir(cache_dir)

    def iter_examples(
        self,
        split: str,
        max_per_subject: int | None = None,
        filter_error_types: set[str] | None = None,
    ) -> Iterable[BenchmarkExample]:
        ds = load_dataset(self.dataset_id, split=split, cache_dir=self.cache_dir)

        limiter = SubjectLimiter(max_per_subject)
        for i, ex in enumerate(ds):
            subject = str(ex.get("subdomain", "") or "default")
            error_type = normalized_error_type(ex.get("error_type"))
            if not include_error_type(error_type, filter_error_types):
                continue
            if not limiter.allow(subject):
                continue

            question = str(ex.get("question", "") or "")
            choices = [str(choice).strip() for choice in list(ex.get("choices", [])) if str(choice).strip()][:4]
            answer_idx = choice_index_from_answer(ex.get("answer", ""), choices, DEFAULT_CHOICE_LABELS)
            if answer_idx is None:
                continue

            example_id = str(ex.get("id", "")) or f"{subject}:{i}"
            meta = {"dataset_id": self.dataset_id}
            if error_type:
                meta["error_type"] = error_type

            yield BenchmarkExample(
                example_id=example_id,
                subject=subject,
                question=question,
                choices=choices,
                answer_idx=answer_idx,
                meta=meta,
                answer_mode="mcq",
                reasoning_profile="general",
            )
