from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.models.base_client import BaseLLMClient
from src.orchestration import AgentClient, OpenAIToolClient, ToolFileCache, ToolOrchestrator, ToolRegistry
from src.orchestration.retrieval_tool import RetrievalTool


def build_agent_client(base_client: BaseLLMClient, tools: list[object], max_tool_calls: int | None) -> AgentClient:
    orchestrator = ToolOrchestrator(client=base_client, tools=tools, max_tool_calls=max_tool_calls)
    return AgentClient(orchestrator)


def build_native_tool_client(
    *,
    base_client: BaseLLMClient,
    retrieval_tool: RetrievalTool | None,
    args: object,
    max_tool_calls: int | None,
    answer_validator: Callable[[str], bool] | None = None,
) -> OpenAIToolClient:
    cache = ToolFileCache(Path(".cache") / "tools")
    max_steps = getattr(args, "tool_calling_steps", getattr(args, "react_steps", 4))
    max_observation_chars = getattr(
        args,
        "tool_calling_observation_chars",
        getattr(args, "react_observation_chars", 1800),
    )
    code_timeout_s = getattr(
        args,
        "tool_calling_code_timeout_s",
        getattr(args, "react_code_timeout_s", 6.0),
    )
    return OpenAIToolClient(
        inner=base_client,
        retrieval_tool=retrieval_tool,
        tool_registry=ToolRegistry(cache=cache),
        max_steps=int(max_steps),
        max_tool_calls=max_tool_calls,
        max_observation_chars=int(max_observation_chars),
        code_timeout_s=float(code_timeout_s),
        parallel_tool_calls=not bool(getattr(args, "disable_parallel_tool_calls", False)),
        answer_validator=answer_validator,
    )
