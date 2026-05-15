from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from src.models.base_client import BaseLLMClient
from src.orchestration.retrieval_tool import RetrievalTool


@dataclass(frozen=True)
class RuntimeContext:
    args: object
    task_name: str
    base_client: BaseLLMClient
    validator: Callable[[str], bool] | None
    max_tool_calls: int | None
    get_retrieval_tool: Callable[[], RetrievalTool]
    tools_enabled: bool
    wrap_with_native_tools: Callable[[BaseLLMClient], BaseLLMClient]


class EvalRuntime(Protocol):
    name: str
    aliases: tuple[str, ...]

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        raise NotImplementedError
