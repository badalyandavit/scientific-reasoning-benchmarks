from __future__ import annotations

from src.models.base_client import BaseLLMClient

from .base import RuntimeContext


class ZeroShotRuntime:
    name = "zero_shot"
    aliases = ("baseline", "zero-shot", "zeroshot")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        return context.wrap_with_native_tools(context.base_client)
