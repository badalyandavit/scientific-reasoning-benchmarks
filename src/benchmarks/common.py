from __future__ import annotations

from src.config import DATASET_CACHE_DIR
from src.utils.io import ensure_dir


def resolve_dataset_cache_dir(cache_dir: str | None = None) -> str | None:
    resolved = cache_dir or DATASET_CACHE_DIR
    if resolved:
        ensure_dir(resolved)
    return resolved


def normalized_error_type(value: object | None) -> str:
    return str(value or "").strip()


def include_error_type(value: object | None, filter_error_types: set[str] | None) -> bool:
    if filter_error_types is None:
        return True
    return normalized_error_type(value) in filter_error_types


def metadata_split_matches(metadata: dict[str, object], split: str) -> bool:
    row_split = normalized_error_type(metadata.get("split"))
    if not row_split:
        return True
    return row_split == split


class SubjectLimiter:
    def __init__(self, max_per_subject: int | None) -> None:
        self.max_per_subject = max_per_subject
        self._counts: dict[str, int] = {}

    def allow(self, subject: str) -> bool:
        if self.max_per_subject is None:
            return True
        seen = self._counts.get(subject, 0)
        if seen >= self.max_per_subject:
            return False
        self._counts[subject] = seen + 1
        return True
