from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvalConfig:
    split: str = "test"

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 128
    stop: list[str] | None = None
    max_workers: int = 1

    max_retries: int = 6
    retry_base_seconds: float = 1.0
