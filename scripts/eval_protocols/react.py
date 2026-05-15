from __future__ import annotations

from pathlib import Path

from src.models.base_client import BaseLLMClient
from src.orchestration import ReActClient, ToolFileCache, ToolRegistry

from .base import RuntimeContext


class ReActRuntime:
    name = "react"
    aliases = ("re_act", "react_runtime", "reason_act", "reasoning_acting")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        if bool(getattr(context.args, "no_tools", False)):
            return context.base_client
        cache = ToolFileCache(Path(".cache") / "tools")
        return ReActClient(
            inner=context.base_client,
            retrieval_tool=context.get_retrieval_tool(),
            tool_registry=ToolRegistry(cache=cache),
            max_steps=int(getattr(context.args, "react_steps", 4)),
            max_tool_calls=context.max_tool_calls,
            step_max_tokens=int(getattr(context.args, "react_step_max_tokens", 512)),
            max_observation_chars=int(getattr(context.args, "react_observation_chars", 1800)),
            code_timeout_s=float(getattr(context.args, "react_code_timeout_s", 6.0)),
        )
