from __future__ import annotations

from src.models.base_client import BaseLLMClient
from src.orchestration import CalculatorTool, CodeExecutionTool, FallbackClient, ReasoningTool, VerificationTool

from .base import RuntimeContext
from .common import build_agent_client


class ReasoningFallbackRuntime:
    name = "reasoning_fallback"
    aliases = ("multi_step", "multi-step", "tool_reasoning_fallback")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        if bool(getattr(context.args, "no_tools", False)):
            return context.base_client
        tools = [
            context.get_retrieval_tool(),
            ReasoningTool(context.base_client),
            CalculatorTool(),
            CodeExecutionTool(),
            VerificationTool(context.base_client),
        ]
        return FallbackClient(
            primary=build_agent_client(context.base_client, tools, context.max_tool_calls),
            fallback=context.base_client,
            validator=context.validator,
        )
