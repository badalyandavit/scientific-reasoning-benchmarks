from __future__ import annotations

from src.models.base_client import BaseLLMClient
from src.models.least_to_most import LeastToMostClient

from .base import RuntimeContext


class LeastToMostRuntime:
    name = "least_to_most"
    aliases = ("least-to-most", "ltm", "least2most")

    def build_client(self, context: RuntimeContext) -> BaseLLMClient:
        return LeastToMostClient(
            inner=context.wrap_with_native_tools(context.base_client),
            max_subproblems=int(getattr(context.args, "least_to_most_max_subproblems", 5)),
            decomposition_max_tokens=int(getattr(context.args, "least_to_most_decomposition_max_tokens", 512)),
            subproblem_max_tokens=int(getattr(context.args, "least_to_most_subproblem_max_tokens", 256)),
            final_max_tokens=int(getattr(context.args, "least_to_most_final_max_tokens", 64)),
        )
