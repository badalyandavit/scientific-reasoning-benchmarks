from __future__ import annotations

from src.models.base_client import BaseLLMClient
from src.orchestration import DebateClient, ReasoningTool

from .base import RuntimeContext
from .common import build_agent_client


class DebateRuntime:
    name = "debate"
    aliases = ("multi_agent_debate", "debate_runtime")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        tools_disabled = bool(getattr(context.args, "no_tools", False))
        if context.tools_enabled:
            debate_agent = context.wrap_with_native_tools(context.base_client)
            judge = context.wrap_with_native_tools(context.base_client)
        elif bool(getattr(context.args, "debate_use_tools", False)) and not tools_disabled:
            debate_agent = build_agent_client(
                context.base_client,
                [context.get_retrieval_tool(), ReasoningTool(context.base_client)],
                context.max_tool_calls,
            )
            judge = context.base_client
        else:
            debate_agent = context.base_client
            judge = context.base_client

        return DebateClient(
            agent_a=debate_agent,
            agent_b=debate_agent,
            judge=judge,
            rounds=int(getattr(context.args, "debate_rounds", 2)),
            agent_max_tokens=int(getattr(context.args, "debate_agent_max_tokens", 256)),
            judge_max_tokens=int(getattr(context.args, "debate_judge_max_tokens", 16)),
        )
