from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from datasets import get_dataset_config_names, load_dataset

from src.benchmark_support.choices import DEFAULT_CHOICE_LABELS, parse_choice_label, parse_default_choice_label
from src.benchmark_support.benchmark import BenchmarkExample, BenchmarkTask
from src.benchmarks.common import SubjectLimiter, include_error_type, normalized_error_type, resolve_dataset_cache_dir


CHOICE_LETTERS = DEFAULT_CHOICE_LABELS


def parse_choice_letter(text: str) -> str | None:
    return parse_default_choice_label(text)


def _cached_dataset_configs(dataset_id: str, cache_dir: str | None) -> list[str]:
    if not cache_dir:
        return []
    dataset_cache_name = dataset_id.replace("/", "___")
    root = Path(cache_dir) / dataset_cache_name
    if not root.exists() or not root.is_dir():
        return []
    configs = [
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".") and any(child.is_dir() for child in path.iterdir())
    ]
    return sorted(configs)


def _hf_offline_mode() -> bool:
    return os.environ.get("HF_DATASETS_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1"


def _list_subjects(dataset_id: str, cache_dir: str | None) -> list[str | None]:
    cached_cfgs = _cached_dataset_configs(dataset_id, cache_dir)
    if _hf_offline_mode() and cached_cfgs:
        return cached_cfgs
    try:
        cfgs = get_dataset_config_names(dataset_id, cache_dir=cache_dir)
        if cfgs and not (cfgs == ["default"] and cached_cfgs):
            return cfgs
    except Exception:
        pass
    if cached_cfgs:
        return cached_cfgs
    return [None]


def _load_subject_dataset(dataset_id: str, subject: str | None, split: str, cache_dir: str | None):
    if subject is None:
        return load_dataset(dataset_id, split=split, cache_dir=cache_dir)
    try:
        return load_dataset(dataset_id, subject, split=split, cache_dir=cache_dir)
    except Exception:
        return load_dataset(dataset_id, split=split, cache_dir=cache_dir)


class MMLUReduxTask(BenchmarkTask):
    name = "mmlu_redux"

    def __init__(self, dataset_id: str = "edinburgh-dawg/mmlu-redux-2.0", cache_dir: str | None = None):
        self.dataset_id = dataset_id
        self.cache_dir = resolve_dataset_cache_dir(cache_dir)

    def iter_examples(
        self,
        split: str,
        max_per_subject: int | None = None,
        filter_error_types: set[str] | None = None,
    ) -> Iterable[BenchmarkExample]:
        subjects = _list_subjects(self.dataset_id, self.cache_dir)

        for subject in subjects:
            subject_name = subject if subject is not None else "default"
            ds = _load_subject_dataset(self.dataset_id, subject, split, self.cache_dir)
            limiter = SubjectLimiter(max_per_subject)
            for i, ex in enumerate(ds):
                error_type = normalized_error_type(ex.get("error_type"))
                if not include_error_type(error_type, filter_error_types):
                    continue
                if not limiter.allow(subject_name):
                    break

                question = str(ex["question"])
                choices = [str(choice).strip() for choice in list(ex["choices"]) if str(choice).strip()][:4]
                answer_idx = int(ex["answer"])
                if answer_idx < 0 or answer_idx >= len(choices):
                    continue

                example_id = f"{subject_name}:{i}"
                meta = {"error_type": error_type or None}

                yield BenchmarkExample(
                    example_id=example_id,
                    subject=subject_name,
                    question=question,
                    choices=choices,
                    answer_idx=answer_idx,
                    meta=meta,
                    answer_mode="mcq",
                    reasoning_profile="legacy_mmlu",
                )
