from __future__ import annotations

from src.models.base_client import BaseLLMClient
from src.orchestration import VerificationTool

from .base import RuntimeContext
from .common import build_agent_client


class RetrievalVerifyRuntime:
    name = "retrieval_verify"
    aliases = ("retrieval+verification", "retrieval_verify_llm", "retrieval-verify")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        if bool(getattr(context.args, "no_tools", False)):
            return context.base_client
        return build_agent_client(
            context.base_client,
            [context.get_retrieval_tool(), VerificationTool(context.base_client)],
            context.max_tool_calls,
        )
