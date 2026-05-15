from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.orchestration.metrics import merge_tool_metrics


_DECOMPOSITION_SYSTEM = """You are implementing least-to-most prompting.
First decompose the original problem into an ordered list of simpler subproblems.
Do not solve the subproblems in this step.
Each subproblem must be answerable using the original problem and answers to earlier subproblems.
Return JSON only with this schema:
{"subproblems": ["first simpler subproblem", "next simpler subproblem", "..."]}
"""

_SOLVE_SYSTEM = """You are implementing least-to-most prompting.
Solve exactly the current subproblem.
Use the original problem and the previous subproblem answers as context.
Return a concise answer to the current subproblem only.
"""


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(str(block["text"]))
    return "\n".join(part for part in parts if part).strip()


def _extract_system_prompt(messages: list[dict[str, object]]) -> str:
    parts = [_content_to_text(message.get("content", "")) for message in messages if message.get("role") == "system"]
    return "\n\n".join(part for part in parts if part).strip()


def _extract_task_prompt(messages: list[dict[str, object]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return _content_to_text(message.get("content", "")).strip()
    if messages:
        return _content_to_text(messages[-1].get("content", "")).strip()
    return ""


def _extract_json_value(text: str) -> object | None:
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    for start, char in enumerate(stripped):
        if char not in "{[":
            continue
        closer = "}" if char == "{" else "]"
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(stripped)):
            current = stripped[index]
            if escape:
                escape = False
                continue
            if current == "\\":
                escape = True
                continue
            if current == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if current == char:
                depth += 1
            elif current == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(stripped[start : index + 1])
                    except json.JSONDecodeError:
                        break
    return None


def _parse_subproblem_items(value: object) -> list[str]:
    if isinstance(value, dict):
        for key in ("subproblems", "sub_problems", "questions", "steps"):
            items = value.get(key)
            if isinstance(items, list):
                return [str(item).strip() for item in items if str(item).strip()]
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _parse_numbered_subproblems(text: str) -> list[str]:
    items: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^(?:[-*]|\d+[\).\:]?)\s*(.+)$", stripped)
        if match is None:
            continue
        item = match.group(1).strip()
        if item:
            items.append(item)
    return items


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        normalized = re.sub(r"\s+", " ", item).strip().casefold()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(item.strip())
    return out


def _parse_subproblems(text: str, *, max_subproblems: int) -> list[str]:
    parsed = _extract_json_value(text)
    items = _parse_subproblem_items(parsed)
    if not items:
        items = _parse_numbered_subproblems(text)
    items = _dedupe_preserve_order(items)
    return items[: max(1, int(max_subproblems))]


def _usage_dict(usage: ChatUsage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "input_tokens": int(usage.input_tokens or 0),
        "output_tokens": int(usage.output_tokens or 0),
        "total_tokens": int(usage.total_tokens if usage.total_tokens is not None else (usage.input_tokens or 0) + (usage.output_tokens or 0)),
    }


def _merge_usage(usages: list[ChatUsage | None]) -> ChatUsage | None:
    seen = False
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for usage in usages:
        data = _usage_dict(usage)
        if data is None:
            continue
        seen = True
        totals["input_tokens"] += data["input_tokens"]
        totals["output_tokens"] += data["output_tokens"]
        totals["total_tokens"] += data["total_tokens"]
    if not seen:
        return None
    return ChatUsage(
        input_tokens=totals["input_tokens"],
        output_tokens=totals["output_tokens"],
        total_tokens=totals["total_tokens"],
    )


@dataclass
class LeastToMostClient(BaseLLMClient):
    inner: BaseLLMClient
    max_subproblems: int = 5
    decomposition_max_tokens: int = 512
    subproblem_max_tokens: int = 256
    final_max_tokens: int = 64

    def __post_init__(self) -> None:
        self.max_subproblems = max(1, int(self.max_subproblems))
        self.decomposition_max_tokens = max(1, int(self.decomposition_max_tokens))
        self.subproblem_max_tokens = max(1, int(self.subproblem_max_tokens))
        self.final_max_tokens = max(1, int(self.final_max_tokens))
        self.model_name = getattr(self.inner, "model_name", None)

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        original_system = _extract_system_prompt(messages)
        task_prompt = _extract_task_prompt(messages)
        usages: list[ChatUsage | None] = []
        call_results: list[ChatResult] = []
        model_name = self.model_name

        decomposition_kwargs = dict(kwargs)
        decomposition_kwargs["max_tokens"] = self.decomposition_max_tokens
        decomposition_result = self.inner.chat_with_meta(
            self._decomposition_messages(original_system=original_system, task_prompt=task_prompt),
            **decomposition_kwargs,
        )
        call_results.append(decomposition_result)
        usages.append(decomposition_result.usage)
        model_name = decomposition_result.model or model_name

        subproblems = _parse_subproblems(decomposition_result.text, max_subproblems=self.max_subproblems)
        if not subproblems:
            subproblems = [task_prompt]

        solved: list[dict[str, str]] = []
        for index, subproblem in enumerate(subproblems, start=1):
            solve_kwargs = dict(kwargs)
            solve_kwargs["max_tokens"] = self.subproblem_max_tokens
            solve_result = self.inner.chat_with_meta(
                self._solve_messages(
                    original_system=original_system,
                    task_prompt=task_prompt,
                    subproblems=subproblems,
                    solved=solved,
                    current_index=index,
                    current_subproblem=subproblem,
                ),
                **solve_kwargs,
            )
            call_results.append(solve_result)
            usages.append(solve_result.usage)
            model_name = solve_result.model or model_name
            solved.append({"subproblem": subproblem, "answer": solve_result.text.strip()})

        final_kwargs = dict(kwargs)
        final_kwargs["max_tokens"] = self.final_max_tokens
        final_result = self.inner.chat_with_meta(
            self._final_messages(original_system=original_system, task_prompt=task_prompt, solved=solved),
            **final_kwargs,
        )
        call_results.append(final_result)
        usages.append(final_result.usage)
        model_name = final_result.model or model_name

        metadata = dict(final_result.metadata or {})
        merged_tool_metrics = merge_tool_metrics(
            [(result.metadata or {}).get("tool_metrics") if result.metadata else None for result in call_results]
        )
        if merged_tool_metrics is not None:
            metadata["tool_metrics"] = merged_tool_metrics
        metadata["least_to_most"] = {
            "subproblems": subproblems,
            "solved_subproblems": solved,
            "decomposition_raw": decomposition_result.text,
            "calls": 2 + len(solved),
        }
        return ChatResult(
            text=final_result.text,
            model=model_name,
            usage=_merge_usage(usages),
            metadata=metadata,
        )

    def _decomposition_messages(self, *, original_system: str, task_prompt: str) -> list[dict[str, object]]:
        user = (
            f"Original task system instruction:\n{original_system or '[none]'}\n\n"
            f"Original problem:\n{task_prompt}\n\n"
            "Decompose the original problem into simpler subproblems ordered from least difficult to most difficult. "
            "The final subproblem should make it possible to produce the exact final answer format required by the original task."
        )
        return [
            {"role": "system", "content": _DECOMPOSITION_SYSTEM},
            {"role": "user", "content": user},
        ]

    def _solve_messages(
        self,
        *,
        original_system: str,
        task_prompt: str,
        subproblems: list[str],
        solved: list[dict[str, str]],
        current_index: int,
        current_subproblem: str,
    ) -> list[dict[str, object]]:
        previous = json.dumps(solved, ensure_ascii=True)
        user = (
            f"Original task system instruction:\n{original_system or '[none]'}\n\n"
            f"Original problem:\n{task_prompt}\n\n"
            f"Ordered subproblems:\n{json.dumps(subproblems, ensure_ascii=True)}\n\n"
            f"Previously solved subproblems:\n{previous if solved else '[none]'}\n\n"
            f"Current subproblem {current_index} of {len(subproblems)}:\n{current_subproblem}\n\n"
            "Answer the current subproblem. Use earlier subproblem answers when they are relevant."
        )
        return [
            {"role": "system", "content": _SOLVE_SYSTEM},
            {"role": "user", "content": user},
        ]

    def _final_messages(
        self,
        *,
        original_system: str,
        task_prompt: str,
        solved: list[dict[str, str]],
    ) -> list[dict[str, object]]:
        user = (
            f"Original problem:\n{task_prompt}\n\n"
            f"Least-to-most subproblem answers:\n{json.dumps(solved, ensure_ascii=True)}\n\n"
            "Using the subproblem answers, return only the final answer required by the original task."
        )
        return [
            {"role": "system", "content": original_system or "Return only the final answer."},
            {"role": "user", "content": user},
        ]


__all__ = ["LeastToMostClient"]
