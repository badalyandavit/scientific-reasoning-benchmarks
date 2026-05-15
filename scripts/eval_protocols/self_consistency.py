from __future__ import annotations

from src.models.base_client import BaseLLMClient
from src.models.self_consistency import SelfConsistencyClient

from .base import RuntimeContext


class SelfConsistencyRuntime:
    name = "self_consistency"
    aliases = ("sc", "self-consistency")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        top_p = getattr(context.args, "self_consistency_top_p", None)
        return SelfConsistencyClient(
            inner=context.wrap_with_native_tools(context.base_client),
            samples=int(getattr(context.args, "self_consistency_samples", 5)),
            temperature=float(getattr(context.args, "self_consistency_temperature", 0.7)),
            top_p=float(top_p) if top_p is not None else None,
        )
