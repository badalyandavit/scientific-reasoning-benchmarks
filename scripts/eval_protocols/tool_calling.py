from __future__ import annotations

from src.models.base_client import BaseLLMClient

from .base import RuntimeContext


class ToolCallingRuntime:
    name = "tool_calling"
    aliases = ("openai_tools", "native_tools", "native_tool_calling")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        return context.wrap_with_native_tools(context.base_client)
