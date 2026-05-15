from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.orchestration.builtin_tools import CodeExecutionTool
from src.orchestration.deterministic_tools import ToolRegistry
from src.orchestration.retrieval_tool import RetrievalTool
from src.orchestration.schemas import OrchestrationState


_REACT_SYSTEM_PROMPT = """You are a ReAct benchmark solver.
You solve the task by alternating brief reasoning with tool actions and observations.

Return JSON only. Do not use markdown.

Allowed response schemas:
{"thought": "brief reason for the next step", "action": "finish", "answer": "A"}
{"thought": "brief reason for the next step", "action": "retrieve", "action_input": {"query": "..."}}
{"thought": "brief reason for the next step", "action": "python", "action_input": {"code": "..."}}
{"thought": "brief reason for the next step", "action": "<deterministic_tool_name>", "action_input": {...}}
{"thought": "brief reason for the next step", "action": "tool", "action_input": {"tool_name": "<deterministic_tool_name>", "tool_args": {...}}}

Use retrieve for factual, historical, scientific, medical, legal, or conceptual questions.
Use deterministic tools for arithmetic, number theory, regex/text counting, JSON lookup, set comparison, and exact text statistics.
Use python only when a short computation or simulation is more reliable than mental arithmetic.
If the answer is already clear, use action finish.
For multiple-choice tasks, finish with only the option label.
"""


@dataclass(slots=True)
class _ActionResult:
    tool_name: str
    observation: str
    success: bool
    skipped: bool = False
    duration_s: float = 0.0
    metadata: dict[str, object] | None = None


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


def _clip(text: object, max_chars: int | None) -> str:
    rendered = str(text or "").strip()
    if max_chars is None or len(rendered) <= max_chars:
        return rendered
    return f"{rendered[:max_chars].rstrip()}\n...[truncated]"


def _extract_json_object(text: str) -> dict[str, object] | None:
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    for start, char in enumerate(stripped):
        if char != "{":
            continue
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
            if current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(stripped[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    return parsed if isinstance(parsed, dict) else None
    return None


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


def _normalize_action(value: object) -> str:
    action = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "final": "finish",
        "answer": "finish",
        "search": "retrieve",
        "retrieval": "retrieve",
        "lookup": "retrieve",
        "code": "python",
        "code_execution": "python",
        "calculate": "calculator",
    }
    return aliases.get(action, action)


def _as_dict(value: object) -> dict[str, object]:
    return dict(value) if isinstance(value, dict) else {}


class ReActClient(BaseLLMClient):
    def __init__(
        self,
        *,
        inner: BaseLLMClient,
        retrieval_tool: RetrievalTool | None = None,
        tool_registry: ToolRegistry | None = None,
        max_steps: int = 4,
        max_tool_calls: int | None = None,
        step_max_tokens: int = 512,
        max_observation_chars: int | None = 1800,
        code_timeout_s: float = 6.0,
    ) -> None:
        self.inner = inner
        self.retrieval_tool = retrieval_tool
        self.tool_registry = tool_registry or ToolRegistry()
        self.max_steps = max(1, int(max_steps))
        self.max_tool_calls = int(max_tool_calls) if max_tool_calls is not None else None
        self.step_max_tokens = int(step_max_tokens)
        self.max_observation_chars = max_observation_chars
        self.code_tool = CodeExecutionTool(timeout_s=code_timeout_s)
        self.model_name = getattr(inner, "model_name", None)

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        t0 = time.perf_counter()
        original_system = _extract_system_prompt(messages)
        task_prompt = _extract_task_prompt(messages)
        available_tools = self._tool_descriptions()
        trace: list[dict[str, object]] = []
        usages: list[ChatUsage | None] = []
        model_name = self.model_name
        tool_calls = 0
        tool_metrics = self._new_tool_metrics()

        for step_idx in range(self.max_steps):
            step_messages = self._build_step_messages(
                original_system=original_system,
                task_prompt=task_prompt,
                available_tools=available_tools,
                trace=trace,
                step_idx=step_idx,
            )
            step_kwargs = dict(kwargs)
            step_kwargs["max_tokens"] = self.step_max_tokens
            step_result = self.inner.chat_with_meta(step_messages, **step_kwargs)
            usages.append(step_result.usage)
            model_name = step_result.model or model_name

            action_payload = _extract_json_object(step_result.text)
            if action_payload is None:
                observation = "Invalid ReAct step: response was not a JSON object. Retry with JSON only."
                trace.append(
                    {
                        "step": step_idx + 1,
                        "raw": step_result.text,
                        "thought": "",
                        "action": "invalid",
                        "action_input": {},
                        "observation": observation,
                        "success": False,
                    }
                )
                continue

            action = _normalize_action(action_payload.get("action"))
            action_input = action_payload.get("action_input", {})
            thought = str(action_payload.get("thought", "")).strip()
            if action == "finish":
                answer = self._final_answer_from_payload(action_payload)
                trace.append(
                    {
                        "step": step_idx + 1,
                        "raw": step_result.text,
                        "thought": thought,
                        "action": "finish",
                        "action_input": self._jsonable(action_input),
                        "observation": "final_answer",
                        "success": True,
                    }
                )
                return ChatResult(
                    text=answer,
                    model=model_name,
                    usage=_merge_usage(usages),
                    metadata=self._metadata(trace, tool_metrics, time.perf_counter() - t0),
                )

            if self._tool_budget_exhausted(tool_calls):
                action_result = _ActionResult(
                    tool_name=action or "unknown",
                    observation="Tool budget exhausted. Finish with the best answer from the current evidence.",
                    success=False,
                    skipped=True,
                    metadata={"reason": "tool_budget"},
                )
            else:
                action_result = self._execute_action(action, action_input, task_prompt)
                tool_calls += 1

            self._accumulate_tool_metrics(tool_metrics, action_result)
            trace.append(
                {
                    "step": step_idx + 1,
                    "raw": step_result.text,
                    "thought": thought,
                    "action": action,
                    "action_input": self._jsonable(action_input),
                    "observation": _clip(action_result.observation, self.max_observation_chars),
                    "success": action_result.success,
                    "skipped": action_result.skipped,
                    "tool_name": action_result.tool_name,
                }
            )

        final_messages = self._build_final_messages(original_system=original_system, task_prompt=task_prompt, trace=trace)
        final_result = self.inner.chat_with_meta(final_messages, **kwargs)
        usages.append(final_result.usage)
        model_name = final_result.model or model_name
        return ChatResult(
            text=final_result.text,
            model=model_name,
            usage=_merge_usage(usages),
            metadata=self._metadata(trace, tool_metrics, time.perf_counter() - t0),
        )

    def _tool_descriptions(self) -> str:
        tools = [
            {
                "tool_name": "retrieve",
                "description": "Retrieve factual or conceptual evidence from configured sources.",
                "args_schema": {"query": "string"},
            },
            {
                "tool_name": "python",
                "description": "Run short Python code for exact computation or simulation.",
                "args_schema": {"code": "string"},
            },
        ]
        tools.extend(self.tool_registry.available_tools())
        return json.dumps(tools, ensure_ascii=True)

    def _build_step_messages(
        self,
        *,
        original_system: str,
        task_prompt: str,
        available_tools: str,
        trace: list[dict[str, object]],
        step_idx: int,
    ) -> list[dict[str, object]]:
        trace_text = json.dumps(trace, ensure_ascii=True)
        user = (
            f"Original task system instruction:\n{original_system or '[none]'}\n\n"
            f"Task:\n{task_prompt}\n\n"
            f"Available tools:\n{available_tools}\n\n"
            f"Prior ReAct steps:\n{trace_text if trace else '[none]'}\n\n"
            f"Step {step_idx + 1} of {self.max_steps}: return the next JSON action."
        )
        return [
            {"role": "system", "content": _REACT_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    def _build_final_messages(
        self,
        *,
        original_system: str,
        task_prompt: str,
        trace: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        user = (
            f"Original task system instruction:\n{original_system or '[none]'}\n\n"
            f"Task:\n{task_prompt}\n\n"
            f"ReAct trace:\n{json.dumps(trace, ensure_ascii=True)}\n\n"
            "Return only the final answer required by the original task."
        )
        return [
            {"role": "system", "content": original_system or "Return only the final answer."},
            {"role": "user", "content": user},
        ]

    def _final_answer_from_payload(self, payload: dict[str, object]) -> str:
        answer = payload.get("answer")
        if answer is None and isinstance(payload.get("action_input"), dict):
            answer = dict(payload["action_input"]).get("answer")
        return str(answer or "").strip()

    def _tool_budget_exhausted(self, tool_calls: int) -> bool:
        return self.max_tool_calls is not None and tool_calls >= self.max_tool_calls

    def _execute_action(self, action: str, action_input: object, task_prompt: str) -> _ActionResult:
        start = time.perf_counter()
        if action == "retrieve":
            result = self._execute_retrieve(action_input, task_prompt)
        elif action == "python":
            result = self._execute_python(action_input)
        elif action == "tool":
            result = self._execute_named_tool(action_input)
        else:
            result = self._execute_deterministic_tool(action, action_input)
        result.duration_s = time.perf_counter() - start
        return result

    def _execute_retrieve(self, action_input: object, task_prompt: str) -> _ActionResult:
        if self.retrieval_tool is None:
            return _ActionResult("retrieve", "Retrieval tool is not configured.", success=False)
        data = _as_dict(action_input)
        query = str(data.get("query", "") if data else action_input or "").strip() or task_prompt
        state = OrchestrationState(question=query)
        result = self.retrieval_tool.run(state)
        output = _as_dict(result.output)
        context = str(output.get("context", "")).strip()
        if result.success:
            observation = context or "Retrieval completed, but no relevant context was returned."
        else:
            observation = result.error or "Retrieval failed."
        return _ActionResult(
            "retrieve",
            _clip(observation, self.max_observation_chars),
            success=result.success,
            metadata=self._jsonable(result.metadata),
        )

    def _execute_python(self, action_input: object) -> _ActionResult:
        data = _as_dict(action_input)
        code = str(data.get("code", "") if data else action_input or "").strip()
        state = OrchestrationState(question=f"```python\n{code}\n```")
        result = self.code_tool.run(state)
        payload = _as_dict(result.output)
        pieces = []
        if payload.get("stdout"):
            pieces.append(f"stdout:\n{payload['stdout']}")
        if payload.get("stderr"):
            pieces.append(f"stderr:\n{payload['stderr']}")
        if "exit_code" in payload:
            pieces.append(f"exit_code: {payload['exit_code']}")
        observation = "\n\n".join(pieces).strip() or result.error or "Python execution produced no output."
        return _ActionResult("python", _clip(observation, self.max_observation_chars), success=result.success, metadata=self._jsonable(result.metadata))

    def _execute_named_tool(self, action_input: object) -> _ActionResult:
        data = _as_dict(action_input)
        tool_name = str(data.get("tool_name", "")).strip()
        tool_args = _as_dict(data.get("tool_args", {}))
        return self._execute_deterministic_tool(tool_name, tool_args)

    def _execute_deterministic_tool(self, tool_name: str, action_input: object) -> _ActionResult:
        normalized_name = _normalize_action(tool_name)
        args = _as_dict(action_input)
        if normalized_name == "calculator" and not args:
            args = {"expression": str(action_input or "")}
        result = self.tool_registry.execute(tool_name=normalized_name, tool_args=args)
        observation = result.result_text if result.success else (result.error or "Tool call failed.")
        metadata = {
            "artifact_id": result.artifact_id,
            "from_cache": result.from_cache,
            "failure_class": result.failure_class,
            "rewrite_hint": result.rewrite_hint,
        }
        return _ActionResult(
            normalized_name,
            _clip(observation, self.max_observation_chars),
            success=result.success,
            metadata={key: value for key, value in metadata.items() if value is not None},
        )

    def _new_tool_metrics(self) -> dict[str, object]:
        return {
            "total_calls": 0,
            "success_calls": 0,
            "error_calls": 0,
            "skipped_calls": 0,
            "used_any": False,
            "tool_time_s": 0.0,
            "by_name": {},
            "react_steps": 0,
        }

    def _accumulate_tool_metrics(self, metrics: dict[str, object], action_result: _ActionResult) -> None:
        metrics["total_calls"] = int(metrics["total_calls"]) + 1
        metrics["tool_time_s"] = float(metrics["tool_time_s"]) + float(action_result.duration_s)
        metrics["used_any"] = bool(metrics["used_any"]) or not action_result.skipped
        metrics["react_steps"] = int(metrics["react_steps"]) + 1
        if action_result.skipped:
            metrics["skipped_calls"] = int(metrics["skipped_calls"]) + 1
        elif action_result.success:
            metrics["success_calls"] = int(metrics["success_calls"]) + 1
        else:
            metrics["error_calls"] = int(metrics["error_calls"]) + 1

        by_name = metrics["by_name"]
        if not isinstance(by_name, dict):
            return
        stats = by_name.setdefault(
            action_result.tool_name,
            {"count": 0, "success": 0, "error": 0, "skipped": 0, "time_s": 0.0},
        )
        if not isinstance(stats, dict):
            return
        stats["count"] = int(stats["count"]) + 1
        stats["time_s"] = float(stats["time_s"]) + float(action_result.duration_s)
        if action_result.skipped:
            stats["skipped"] = int(stats["skipped"]) + 1
        elif action_result.success:
            stats["success"] = int(stats["success"]) + 1
        else:
            stats["error"] = int(stats["error"]) + 1

    def _metadata(self, trace: list[dict[str, object]], tool_metrics: dict[str, object], total_time_s: float) -> dict[str, object]:
        metadata = dict(tool_metrics)
        metadata["react_steps"] = len(trace)
        metadata["total_time_s"] = total_time_s
        return {
            "react_trace": trace,
            "tool_metrics": metadata,
        }

    def _jsonable(self, value: object) -> object:
        try:
            json.dumps(value, ensure_ascii=True)
            return value
        except TypeError:
            return str(value)


__all__ = ["ReActClient"]
