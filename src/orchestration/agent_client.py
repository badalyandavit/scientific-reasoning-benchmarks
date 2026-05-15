from __future__ import annotations

from typing import Any, Callable

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.orchestration.metrics import merge_tool_metrics
from src.orchestration.orchestrator import ToolOrchestrator
from src.orchestration.schemas import ToolResult


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(str(block["text"]))
    return "\n".join(part for part in parts if part).strip()


def _extract_system_prompt(messages: list[dict[str, object]]) -> str | None:
    parts = [_content_to_text(m.get("content", "")) for m in messages if m.get("role") == "system"]
    combined = "\n\n".join([p for p in parts if p]).strip()
    return combined or None


def _extract_question(messages: list[dict[str, object]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _content_to_text(msg.get("content", "")).strip()
    if messages:
        return _content_to_text(messages[-1].get("content", "")).strip()
    return ""


def _summarize_tool_results(tool_results: list[ToolResult]) -> dict[str, Any]:
    total = len(tool_results)
    success = sum(1 for r in tool_results if r.success and not r.skipped)
    skipped = sum(1 for r in tool_results if r.skipped)
    error = total - success - skipped

    by_name: dict[str, dict[str, Any]] = {}
    tool_time_s = 0.0
    tool_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    usage_count = 0
    models: set[str] = set()
    for r in tool_results:
        meta = r.metadata or {}
        dur = float(meta.get("duration_s", 0.0) or 0.0)
        tool_time_s += dur
        model_name = meta.get("model")
        if isinstance(model_name, str) and model_name.strip():
            models.add(model_name.strip())
        usage = meta.get("usage")
        if isinstance(usage, dict):
            tool_usage["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
            tool_usage["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
            tool_usage["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
            usage_count += 1
        stats = by_name.setdefault(
            r.name,
            {
                "count": 0,
                "success": 0,
                "skipped": 0,
                "error": 0,
                "time_s": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
        )
        stats["count"] += 1
        stats["time_s"] += dur
        if isinstance(usage, dict):
            stats["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
            stats["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
            stats["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
        if r.skipped:
            stats["skipped"] += 1
        elif r.success:
            stats["success"] += 1
        else:
            stats["error"] += 1

    used_any = (total - skipped) > 0
    return {
        "total_calls": total,
        "success_calls": success,
        "error_calls": error,
        "skipped_calls": skipped,
        "used_any": used_any,
        "tool_time_s": tool_time_s,
        "by_name": by_name,
        "tool_usage": (tool_usage if usage_count > 0 else None),
        "tool_models": sorted(models),
    }


def _merge_usage(usages: list[ChatUsage | None]) -> ChatUsage | None:
    totals = {"input": 0, "output": 0, "total": 0}
    saw = False
    for usage in usages:
        if usage is None:
            continue
        saw = True
        totals["input"] += int(usage.input_tokens or 0)
        totals["output"] += int(usage.output_tokens or 0)
        totals["total"] += int(usage.total_tokens or 0)
    if not saw:
        return None
    return ChatUsage(
        input_tokens=totals["input"],
        output_tokens=totals["output"],
        total_tokens=totals["total"],
    )


def _chat_usage_from_dict(usage: dict[str, Any] | None) -> ChatUsage | None:
    if not usage:
        return None
    return ChatUsage(
        input_tokens=int(usage.get("input_tokens", 0) or 0),
        output_tokens=int(usage.get("output_tokens", 0) or 0),
        total_tokens=int(usage.get("total_tokens", 0) or 0),
    )


class AgentClient(BaseLLMClient):
    def __init__(self, orchestrator: ToolOrchestrator):
        self.orchestrator = orchestrator

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        system_prompt = _extract_system_prompt(messages)
        question = _extract_question(messages)
        result = self.orchestrator.answer(question, system_prompt=system_prompt, **kwargs)
        tool_results = list(result.state.metadata.get("tool_results", []))
        tool_metrics = _summarize_tool_results(tool_results)
        merged_usage = _merge_usage([result.usage, _chat_usage_from_dict(tool_metrics.get("tool_usage"))])

        tool_metrics["llm_time_s"] = result.state.metadata.get("llm_time_s")
        tool_metrics["total_time_s"] = result.state.metadata.get("total_time_s")
        tool_metrics["tool_time_s"] = result.state.metadata.get("tool_time_s", tool_metrics["tool_time_s"])

        metadata = {
            "tool_metrics": tool_metrics,
            "tool_results": tool_results,
        }
        return ChatResult(
            text=result.text,
            model=result.model,
            usage=merged_usage or result.usage,
            metadata=metadata,
        )


class FallbackClient(BaseLLMClient):
    def __init__(
        self,
        primary: BaseLLMClient,
        fallback: BaseLLMClient,
        validator: Callable[[str], bool] | None = None,
    ):
        self.primary = primary
        self.fallback = fallback
        self.validator = validator or (lambda text: bool((text or "").strip()))

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        primary_res = self.primary.chat_with_meta(messages, **kwargs)
        if self.validator(primary_res.text):
            metadata = dict(primary_res.metadata or {})
            metadata["fallback_used"] = False
            return ChatResult(
                text=primary_res.text,
                model=primary_res.model,
                usage=primary_res.usage,
                metadata=metadata,
            )

        fallback_res = self.fallback.chat_with_meta(messages, **kwargs)
        merged_usage = _merge_usage([primary_res.usage, fallback_res.usage])
        merged_tool_metrics = merge_tool_metrics(
            [
                (primary_res.metadata or {}).get("tool_metrics") if primary_res.metadata else None,
                (fallback_res.metadata or {}).get("tool_metrics") if fallback_res.metadata else None,
            ]
        )
        metadata = {
            "fallback_used": True,
            "primary_text": primary_res.text,
            "fallback_text": fallback_res.text,
        }
        if merged_tool_metrics is not None:
            metadata["tool_metrics"] = merged_tool_metrics
        return ChatResult(
            text=fallback_res.text,
            model=fallback_res.model,
            usage=merged_usage or fallback_res.usage,
            metadata=metadata,
        )

class DebateClient(BaseLLMClient):
    def __init__(
        self,
        agent_a: BaseLLMClient,
        agent_b: BaseLLMClient,
        judge: BaseLLMClient,
        rounds: int = 2,
        agent_max_tokens: int = 256,
        judge_max_tokens: int = 16,
        agent_temperature: float = 0.2,
        judge_temperature: float = 0.0,
    ):
        self.agent_a = agent_a
        self.agent_b = agent_b
        self.judge = judge
        self.rounds = max(1, int(rounds))
        self.agent_max_tokens = int(agent_max_tokens)
        self.judge_max_tokens = int(judge_max_tokens)
        self.agent_temperature = float(agent_temperature)
        self.judge_temperature = float(judge_temperature)

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        question = _extract_question(messages)

        agent_kwargs = dict(kwargs)
        agent_kwargs.setdefault("max_tokens", self.agent_max_tokens)
        agent_kwargs.setdefault("temperature", self.agent_temperature)

        judge_kwargs = dict(kwargs)
        judge_kwargs.setdefault("max_tokens", self.judge_max_tokens)
        judge_kwargs.setdefault("temperature", self.judge_temperature)

        system_agent = (
            "You are debating another agent. Provide a brief rationale and end with "
            "'Answer: <letter>'."
        )
        system_judge = "You are an impartial judge. Return only the final answer letter."

        agent_a_text = None
        agent_b_text = None
        agent_results = []

        for round_idx in range(self.rounds):
            prompt_a = self._agent_prompt(question, agent_b_text, round_idx)
            res_a = self.agent_a.chat_with_meta(
                [
                    {"role": "system", "content": system_agent},
                    {"role": "user", "content": prompt_a},
                ],
                **agent_kwargs,
            )
            agent_a_text = res_a.text
            agent_results.append(res_a)

            prompt_b = self._agent_prompt(question, agent_a_text, round_idx)
            res_b = self.agent_b.chat_with_meta(
                [
                    {"role": "system", "content": system_agent},
                    {"role": "user", "content": prompt_b},
                ],
                **agent_kwargs,
            )
            agent_b_text = res_b.text
            agent_results.append(res_b)

        judge_prompt = (
            f"Question:\n{question}\n\n"
            f"Agent A:\n{agent_a_text}\n\n"
            f"Agent B:\n{agent_b_text}\n\n"
            "Return only the final answer letter."
        )
        judge_res = self.judge.chat_with_meta(
            [
                {"role": "system", "content": system_judge},
                {"role": "user", "content": judge_prompt},
            ],
            **judge_kwargs,
        )

        merged_usage = _merge_usage([r.usage for r in agent_results] + [judge_res.usage])
        merged_tool_metrics = merge_tool_metrics(
            [
                (r.metadata or {}).get("tool_metrics") if r.metadata else None
                for r in (agent_results + [judge_res])
            ]
        )

        metadata = {
            "debate_rounds": self.rounds,
            "agent_a_text": agent_a_text,
            "agent_b_text": agent_b_text,
        }
        if merged_tool_metrics is not None:
            metadata["tool_metrics"] = merged_tool_metrics

        return ChatResult(
            text=judge_res.text,
            model=judge_res.model,
            usage=merged_usage or judge_res.usage,
            metadata=metadata,
        )

    @staticmethod
    def _agent_prompt(question: str, opponent: str | None, round_idx: int) -> str:
        if not opponent:
            return f"Question:\n{question}\n\nProvide your reasoning and final answer."
        return (
            f"Question:\n{question}\n\n"
            f"Opponent response:\n{opponent}\n\n"
            "Provide a rebuttal and your final answer."
        )
