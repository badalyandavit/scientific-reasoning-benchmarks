from __future__ import annotations

from src.models.base_client import BaseLLMClient

from .base import EvalRuntime, RuntimeContext
from .debate import DebateRuntime
from .least_to_most import LeastToMostRuntime
from .react import ReActRuntime
from .reasoning_fallback import ReasoningFallbackRuntime
from .retrieval import RetrievalRuntime
from .retrieval_verify import RetrievalVerifyRuntime
from .self_consistency import SelfConsistencyRuntime
from .tool_calling import ToolCallingRuntime
from .zero_shot import ZeroShotRuntime


RUNTIMES: tuple[EvalRuntime, ...] = (
    ZeroShotRuntime(),
    SelfConsistencyRuntime(),
    LeastToMostRuntime(),
    ReActRuntime(),
    ToolCallingRuntime(),
    RetrievalRuntime(),
    RetrievalVerifyRuntime(),
    ReasoningFallbackRuntime(),
    DebateRuntime(),
)
CANONICAL_RUNTIME_NAMES = tuple(runtime.name for runtime in RUNTIMES)
RUNTIME_BY_NAME = {runtime.name: runtime for runtime in RUNTIMES}
RUNTIME_ALIASES = {
    alias: runtime.name
    for runtime in RUNTIMES
    for alias in runtime.aliases
}


def canonicalize_runtime_name(name: str) -> str:
    normalized = name.strip().lower()
    return RUNTIME_ALIASES.get(normalized, normalized)


def parse_runtime_names(value: str | None) -> list[str]:
    if not value:
        return list(CANONICAL_RUNTIME_NAMES)
    names: list[str] = []
    for item in value.split(","):
        normalized = canonicalize_runtime_name(item)
        if normalized and normalized not in names:
            names.append(normalized)
    return names


def build_runtime_clients(
    context: RuntimeContext,
    runtime_names: list[str] | None = None,
) -> dict[str, BaseLLMClient]:
    names = runtime_names or list(CANONICAL_RUNTIME_NAMES)
    clients: dict[str, BaseLLMClient] = {}
    for raw_name in names:
        name = canonicalize_runtime_name(raw_name)
        runtime = RUNTIME_BY_NAME.get(name)
        if runtime is None:
            continue
        clients[name] = runtime.build_client(context)
    return clients
