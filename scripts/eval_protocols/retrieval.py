from __future__ import annotations

from src.models.base_client import BaseLLMClient

from .base import RuntimeContext
from .common import build_agent_client


class RetrievalRuntime:
    name = "retrieval"
    aliases = ("retrieval_llm", "retrieval-llm")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        if bool(getattr(context.args, "no_tools", False)):
            return context.base_client
        return build_agent_client(
            context.base_client,
            [context.get_retrieval_tool()],
            context.max_tool_calls,
        )
