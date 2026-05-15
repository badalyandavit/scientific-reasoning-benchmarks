from __future__ import annotations

import time
from typing import Iterable

from src.models.base_client import BaseLLMClient
from src.orchestration.tool import Tool
from src.orchestration.schemas import OrchestrationState, OrchestratorResult, ToolResult

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the provided context when it is relevant. "
    "If the context is insufficient, say so and answer with best effort."
)


def _split_tools(tools: Iterable[Tool]) -> tuple[list[Tool], list[Tool]]:
    pre: list[Tool] = []
    post: list[Tool] = []
    for tool in tools:
        if tool.stage == "pre":
            pre.append(tool)
        elif tool.stage == "post":
            post.append(tool)
        else:
            raise ValueError(f"Unsupported tool stage: {tool.stage}")
    return pre, post


def _build_messages(state: OrchestrationState, system_prompt: str | None) -> list[dict[str, str]]:
    context = "\n\n".join([c for c in state.context_blocks if c]).strip()
    if context:
        user_content = (
            f"Question:\n{state.question}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )
    else:
        user_content = f"Question:\n{state.question}\n\nAnswer:"

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})
    return messages


class ToolOrchestrator:
    def __init__(
        self,
        client: BaseLLMClient,
        tools: Iterable[Tool] | None = None,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        max_tool_calls: int | None = None,
    ):
        self.client = client
        self.tools = list(tools or [])
        self.system_prompt = system_prompt
        self.max_tool_calls = int(max_tool_calls) if max_tool_calls is not None else None

    def answer(
        self,
        question: str,
        system_prompt: str | None = None,
        **kwargs: object,
    ) -> OrchestratorResult:
        t0 = time.perf_counter()
        state = OrchestrationState(question=question)
        state.metadata["tool_results"] = []
        pre_tools, post_tools = _split_tools(self.tools)
        tool_time_s = 0.0
        tool_calls = 0

        for tool in pre_tools:
            if self._budget_exhausted(tool_calls):
                state.metadata["tool_results"].append(self._skip_tool(tool, reason="tool_budget"))
                continue
            result, elapsed = self._run_tool(tool, state)
            tool_time_s += elapsed
            state.metadata["tool_results"].append(result)
            tool_calls += 1

        messages = _build_messages(state, system_prompt or self.system_prompt)
        llm_t0 = time.perf_counter()
        llm_result = self.client.chat_with_meta(messages, **kwargs)
        llm_time_s = time.perf_counter() - llm_t0
        state.llm_response = llm_result.text

        for tool in post_tools:
            if self._budget_exhausted(tool_calls):
                state.metadata["tool_results"].append(self._skip_tool(tool, reason="tool_budget"))
                continue
            result, elapsed = self._run_tool(tool, state)
            tool_time_s += elapsed
            state.metadata["tool_results"].append(result)
            tool_calls += 1

        state.metadata["tool_time_s"] = tool_time_s
        state.metadata["llm_time_s"] = llm_time_s
        state.metadata["total_time_s"] = time.perf_counter() - t0
        state.metadata["tool_calls_executed"] = tool_calls
        state.metadata["tool_call_budget"] = self.max_tool_calls

        return OrchestratorResult(
            text=llm_result.text,
            state=state,
            model=llm_result.model,
            usage=llm_result.usage,
        )

    def _run_tool(self, tool: Tool, state: OrchestrationState) -> tuple[ToolResult, float]:
        t0 = time.perf_counter()
        result = tool.run(state)
        elapsed = time.perf_counter() - t0
        meta = dict(result.metadata or {})
        if "duration_s" not in meta:
            meta["duration_s"] = elapsed
        return (
            ToolResult(
                name=result.name,
                success=result.success,
                skipped=result.skipped,
                output=result.output,
                error=result.error,
                metadata=meta,
            ),
            elapsed,
        )

    def _budget_exhausted(self, tool_calls: int) -> bool:
        if self.max_tool_calls is None:
            return False
        return tool_calls >= self.max_tool_calls

    @staticmethod
    def _skip_tool(tool: Tool, reason: str) -> ToolResult:
        return ToolResult(
            name=tool.name,
            success=True,
            skipped=True,
            metadata={"reason": reason},
        )
