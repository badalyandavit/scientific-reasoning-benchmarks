from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.orchestration.builtin_tools import CodeExecutionTool
from src.orchestration.deterministic_tools import ToolRegistry
from src.orchestration.retrieval_tool import RetrievalTool
from src.orchestration.schemas import OrchestrationState


@dataclass(slots=True)
class _ToolCallOutcome:
    name: str
    content: str
    success: bool
    skipped: bool = False
    duration_s: float = 0.0
    metadata: dict[str, object] | None = None


def _merge_usage(usages: list[ChatUsage | None]) -> ChatUsage | None:
    seen = False
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for usage in usages:
        if usage is None:
            continue
        seen = True
        totals["input_tokens"] += int(usage.input_tokens or 0)
        totals["output_tokens"] += int(usage.output_tokens or 0)
        totals["total_tokens"] += int(
            usage.total_tokens
            if usage.total_tokens is not None
            else (usage.input_tokens or 0) + (usage.output_tokens or 0)
        )
    if not seen:
        return None
    return ChatUsage(
        input_tokens=totals["input_tokens"],
        output_tokens=totals["output_tokens"],
        total_tokens=totals["total_tokens"],
    )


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


def _schema_for_kind(kind: object) -> tuple[dict[str, object], bool]:
    kind_text = str(kind or "string").strip().lower()
    required = not kind_text.endswith("_optional")
    kind_text = kind_text.removesuffix("_optional")
    if kind_text == "integer":
        return {"type": "integer"}, required
    if kind_text == "number":
        return {"type": "number"}, required
    if kind_text == "boolean":
        return {"type": "boolean"}, required
    if kind_text == "array_of_strings":
        return {"type": "array", "items": {"type": "string"}}, required
    if kind_text == "array_of_numbers":
        return {"type": "array", "items": {"type": "number"}}, required
    if kind_text == "string_or_integer":
        return {"anyOf": [{"type": "string"}, {"type": "integer"}]}, required
    return {"type": "string"}, required


def _tool_spec(name: str, description: str, args_schema: dict[str, object]) -> dict[str, object]:
    properties: dict[str, object] = {}
    required: list[str] = []
    for arg_name, arg_kind in args_schema.items():
        schema, is_required = _schema_for_kind(arg_kind)
        properties[arg_name] = schema
        if is_required:
            required.append(arg_name)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _parse_arguments(raw_arguments: object) -> tuple[dict[str, object], str | None]:
    if isinstance(raw_arguments, dict):
        return dict(raw_arguments), None
    try:
        parsed = json.loads(str(raw_arguments or "{}"))
    except json.JSONDecodeError as exc:
        return {}, f"Invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return {}, "Tool arguments must decode to a JSON object."
    return parsed, None


class OpenAIToolClient(BaseLLMClient):
    """Model-driven tool loop using OpenAI Chat Completions tool-call syntax."""

    def __init__(
        self,
        *,
        inner: BaseLLMClient,
        retrieval_tool: RetrievalTool | None = None,
        tool_registry: ToolRegistry | None = None,
        max_steps: int = 4,
        max_tool_calls: int | None = None,
        max_observation_chars: int | None = 1800,
        code_timeout_s: float = 6.0,
        parallel_tool_calls: bool = True,
        answer_validator: Callable[[str], bool] | None = None,
    ) -> None:
        self.inner = inner
        self.retrieval_tool = retrieval_tool
        self.tool_registry = tool_registry or ToolRegistry()
        self.max_steps = max(1, int(max_steps))
        self.max_tool_calls = int(max_tool_calls) if max_tool_calls is not None else None
        self.max_observation_chars = max_observation_chars
        self.code_tool = CodeExecutionTool(timeout_s=code_timeout_s)
        self.parallel_tool_calls = bool(parallel_tool_calls)
        self.answer_validator = answer_validator
        self.model_name = getattr(inner, "model_name", None)

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        t0 = time.perf_counter()
        conversation = [dict(message) for message in messages]
        task_prompt = _extract_task_prompt(conversation)
        tools = self._tool_specs()
        usages: list[ChatUsage | None] = []
        trace: list[dict[str, object]] = []
        tool_metrics = self._new_tool_metrics()
        model_name = self.model_name
        tool_calls_executed = 0
        final_result: ChatResult | None = None
        answer_repair: dict[str, object] = {"attempted": False, "used": False}

        for _step in range(self.max_steps):
            call_kwargs = dict(kwargs)
            call_kwargs["stream"] = False
            if tools and not self._budget_exhausted(tool_calls_executed):
                call_kwargs["tools"] = tools
                call_kwargs["tool_choice"] = "auto"
                call_kwargs["parallel_tool_calls"] = self.parallel_tool_calls
            result = self.inner.chat_with_meta(conversation, **call_kwargs)
            usages.append(result.usage)
            model_name = result.model or model_name
            tool_calls = self._extract_tool_calls(result)
            if not tool_calls:
                final_result = result
                break

            conversation.append(
                {
                    "role": "assistant",
                    "content": result.text or None,
                    "tool_calls": tool_calls,
                }
            )
            for tool_call in tool_calls:
                outcome: _ToolCallOutcome
                if self._budget_exhausted(tool_calls_executed):
                    outcome = _ToolCallOutcome(
                        name=self._tool_name(tool_call),
                        content="Tool budget exhausted. Return the final answer from the current evidence.",
                        success=False,
                        skipped=True,
                        metadata={"reason": "tool_budget"},
                    )
                else:
                    outcome = self._execute_tool_call(tool_call, task_prompt)
                    tool_calls_executed += 1
                self._accumulate_tool_metrics(tool_metrics, outcome)
                trace.append(
                    {
                        "tool_call_id": str(tool_call.get("id", "")),
                        "tool_name": outcome.name,
                        "success": outcome.success,
                        "skipped": outcome.skipped,
                        "observation": _clip(outcome.content, self.max_observation_chars),
                        "metadata": outcome.metadata or {},
                    }
                )
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tool_call.get("id", "")),
                        "content": _clip(outcome.content, self.max_observation_chars),
                    }
                )

        if final_result is None:
            conversation.append(
                {
                    "role": "user",
                    "content": "Return only the final answer required by the original task using the available tool results.",
                }
            )
            final_kwargs = dict(kwargs)
            final_kwargs["stream"] = False
            final_result = self.inner.chat_with_meta(conversation, **final_kwargs)
            usages.append(final_result.usage)
            model_name = final_result.model or model_name

        if tool_calls_executed == 0 and self._needs_answer_repair(final_result):
            repair_result = self._repair_answer(messages, final_result, kwargs)
            usages.append(repair_result.usage)
            model_name = repair_result.model or model_name
            repair_valid = self._answer_is_valid(repair_result.text)
            answer_repair = {
                "attempted": True,
                "used": repair_valid,
                "repair_valid": repair_valid,
            }
            if repair_valid:
                final_result = repair_result

        metadata = dict(final_result.metadata or {})
        metadata["tool_metrics"] = {
            **tool_metrics,
            "total_time_s": time.perf_counter() - t0,
            "tool_call_budget": self.max_tool_calls,
        }
        metadata["tool_trace"] = trace
        if answer_repair["attempted"]:
            metadata["answer_repair"] = answer_repair
        return ChatResult(
            text=final_result.text,
            model=model_name,
            usage=_merge_usage(usages) or final_result.usage,
            metadata=metadata,
        )

    def _answer_is_valid(self, text: str) -> bool:
        if self.answer_validator is None:
            return True
        try:
            return bool(self.answer_validator(text))
        except Exception:
            return False

    def _needs_answer_repair(self, result: ChatResult | None) -> bool:
        if result is None or self.answer_validator is None:
            return False
        return not self._answer_is_valid(result.text)

    def _repair_answer(
        self,
        original_messages: list[dict[str, object]],
        prior_result: ChatResult,
        kwargs: dict[str, Any],
    ) -> ChatResult:
        repair_messages = [dict(message) for message in original_messages]
        repair_messages.append({"role": "assistant", "content": prior_result.text})
        repair_messages.append(
            {
                "role": "user",
                "content": (
                    "Your previous response did not follow the required answer format. "
                    "Return only the final answer label. Do not explain."
                ),
            }
        )
        repair_kwargs = self._without_tool_kwargs(kwargs)
        repair_kwargs["stream"] = False
        if "max_tokens" in repair_kwargs:
            try:
                repair_kwargs["max_tokens"] = min(int(repair_kwargs["max_tokens"]), 16)
            except (TypeError, ValueError):
                repair_kwargs["max_tokens"] = 16
        else:
            repair_kwargs["max_tokens"] = 16
        return self.inner.chat_with_meta(repair_messages, **repair_kwargs)

    def _without_tool_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        cleaned = dict(kwargs)
        for key in ("tools", "tool_choice", "parallel_tool_calls"):
            cleaned.pop(key, None)
        return cleaned

    def _tool_specs(self) -> list[dict[str, object]]:
        specs: list[dict[str, object]] = []
        deterministic_specs: list[dict[str, object]] = []
        calculator_spec: dict[str, object] | None = None
        for item in self.tool_registry.available_tools():
            name = str(item.get("tool_name", "")).strip()
            description = str(item.get("description", "")).strip()
            args_schema = item.get("args_schema", {})
            if not name or not isinstance(args_schema, dict):
                continue
            spec = _tool_spec(name, description, args_schema)
            if name == "calculator":
                calculator_spec = spec
            else:
                deterministic_specs.append(spec)
        if calculator_spec is not None:
            specs.append(calculator_spec)
        specs.append(
            _tool_spec(
                "python",
                "Run short Python code for exact computation or simulation.",
                {"code": "string"},
            )
        )
        specs.extend(deterministic_specs)
        if self.retrieval_tool is not None:
            specs.append(
                _tool_spec(
                    "retrieve",
                    "Retrieve factual or conceptual evidence from configured sources.",
                    {"query": "string"},
                )
            )
        return specs

    def _extract_tool_calls(self, result: ChatResult) -> list[dict[str, object]]:
        metadata = result.metadata or {}
        raw = metadata.get("tool_calls", [])
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, dict)]

    def _tool_name(self, tool_call: dict[str, object]) -> str:
        function = tool_call.get("function")
        if isinstance(function, dict):
            return str(function.get("name", "")).strip()
        return ""

    def _execute_tool_call(self, tool_call: dict[str, object], task_prompt: str) -> _ToolCallOutcome:
        start = time.perf_counter()
        name = self._tool_name(tool_call)
        function = tool_call.get("function")
        raw_arguments = function.get("arguments", "{}") if isinstance(function, dict) else "{}"
        args, parse_error = _parse_arguments(raw_arguments)
        if parse_error:
            outcome = _ToolCallOutcome(name=name or "unknown", content=parse_error, success=False)
        elif name == "retrieve":
            outcome = self._execute_retrieve(args, task_prompt)
        elif name == "python":
            outcome = self._execute_python(args)
        else:
            outcome = self._execute_deterministic_tool(name, args)
        outcome.duration_s = time.perf_counter() - start
        return outcome

    def _execute_retrieve(self, args: dict[str, object], task_prompt: str) -> _ToolCallOutcome:
        if self.retrieval_tool is None:
            return _ToolCallOutcome("retrieve", "Retrieval tool is not configured.", success=False)
        query = str(args.get("query", "") or task_prompt).strip()
        state = OrchestrationState(question=query)
        result = self.retrieval_tool.run(state)
        output = result.output if isinstance(result.output, dict) else {}
        context = str(output.get("context", "")).strip()
        if result.success:
            content = context or "Retrieval completed, but no relevant context was returned."
        else:
            content = result.error or "Retrieval failed."
        return _ToolCallOutcome(
            "retrieve",
            content,
            success=result.success,
            metadata=dict(result.metadata or {}),
        )

    def _execute_python(self, args: dict[str, object]) -> _ToolCallOutcome:
        code = str(args.get("code", "")).strip()
        state = OrchestrationState(question=f"```python\n{code}\n```")
        result = self.code_tool.run(state)
        payload = result.output if isinstance(result.output, dict) else {}
        pieces = []
        if payload.get("stdout"):
            pieces.append(f"stdout:\n{payload['stdout']}")
        if payload.get("stderr"):
            pieces.append(f"stderr:\n{payload['stderr']}")
        if "exit_code" in payload:
            pieces.append(f"exit_code: {payload['exit_code']}")
        content = "\n\n".join(pieces).strip() or result.error or "Python execution produced no output."
        return _ToolCallOutcome("python", content, success=result.success, metadata=dict(result.metadata or {}))

    def _execute_deterministic_tool(self, name: str, args: dict[str, object]) -> _ToolCallOutcome:
        result = self.tool_registry.execute(tool_name=name, tool_args=args)
        payload: dict[str, object] = {
            "success": result.success,
            "result": result.result_text,
            "error": result.error,
            "normalized_args": result.normalized_args,
        }
        if result.rewrite_hint:
            payload["rewrite_hint"] = result.rewrite_hint
        return _ToolCallOutcome(
            name,
            json.dumps({key: value for key, value in payload.items() if value is not None}, ensure_ascii=True),
            success=result.success,
            metadata={
                "artifact_id": result.artifact_id,
                "from_cache": result.from_cache,
                "failure_class": result.failure_class,
            },
        )

    def _budget_exhausted(self, tool_calls_executed: int) -> bool:
        return self.max_tool_calls is not None and tool_calls_executed >= self.max_tool_calls

    def _new_tool_metrics(self) -> dict[str, object]:
        return {
            "total_calls": 0,
            "success_calls": 0,
            "error_calls": 0,
            "skipped_calls": 0,
            "used_any": False,
            "tool_time_s": 0.0,
            "by_name": {},
        }

    def _accumulate_tool_metrics(self, metrics: dict[str, object], outcome: _ToolCallOutcome) -> None:
        metrics["total_calls"] = int(metrics["total_calls"]) + 1
        metrics["tool_time_s"] = float(metrics["tool_time_s"]) + float(outcome.duration_s)
        metrics["used_any"] = bool(metrics["used_any"]) or not outcome.skipped
        if outcome.skipped:
            metrics["skipped_calls"] = int(metrics["skipped_calls"]) + 1
        elif outcome.success:
            metrics["success_calls"] = int(metrics["success_calls"]) + 1
        else:
            metrics["error_calls"] = int(metrics["error_calls"]) + 1

        by_name = metrics["by_name"]
        if not isinstance(by_name, dict):
            return
        stats = by_name.setdefault(
            outcome.name,
            {"count": 0, "success": 0, "error": 0, "skipped": 0, "time_s": 0.0},
        )
        if isinstance(stats, dict):
            stats["count"] = int(stats["count"]) + 1
            stats["time_s"] = float(stats["time_s"]) + float(outcome.duration_s)
            if outcome.skipped:
                stats["skipped"] = int(stats["skipped"]) + 1
            elif outcome.success:
                stats["success"] = int(stats["success"]) + 1
            else:
                stats["error"] = int(stats["error"]) + 1
