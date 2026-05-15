from __future__ import annotations

import asyncio
from dataclasses import dataclass
import random
from typing import Any, Callable

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage, sanitize_chat_messages
from src.models.openai_factory import OpenAIClientConfig, ThreadLocalOpenAIClientFactory


@dataclass(frozen=True)
class OpenAIModelDefaults:
    model_name: str = "gpt-5.4-nano"
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 1024
    reasoning_effort: str | None = "medium"


DEFAULT_OPENAI_MODEL = OpenAIModelDefaults()


def _uses_max_completion_tokens(model_name: str) -> bool:
    lowered = model_name.lower()
    return lowered.startswith(("gpt-5", "o1", "o3", "o4"))


def _supports_sampling_controls(model_name: str) -> bool:
    return not _uses_max_completion_tokens(model_name)


class OpenAIClient(BaseLLMClient):
    def __init__(
        self,
        model_name: str | None = None,
        *,
        openai_factory: ThreadLocalOpenAIClientFactory | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
        reasoning_effort: str | None = None,
        extra_body: dict[str, object] | None = None,
        stream: bool = False,
        async_batch: bool = False,
        async_client_cls: Callable[..., Any] | None = None,
    ):
        self.openai_factory = openai_factory or ThreadLocalOpenAIClientFactory(
            OpenAIClientConfig(api_key=api_key, base_url=base_url, timeout_s=timeout_s)
        )
        self._async_client_kwargs = self.openai_factory.config.client_kwargs()
        self._async_client_cls = async_client_cls
        self.model_name = model_name or DEFAULT_OPENAI_MODEL.model_name
        self.reasoning_effort = reasoning_effort
        self.extra_body = dict(extra_body or {})
        self.stream = bool(stream)
        self.supports_async_batch = bool(async_batch)

    def _client(self) -> Any:
        return self.openai_factory.client()

    def _async_client(self) -> Any:
        client_cls = self._async_client_cls
        if client_cls is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise RuntimeError("Async OpenAI client requested but package 'openai' is not installed.") from exc
            client_cls = AsyncOpenAI
        return client_cls(**self._async_client_kwargs)

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        payload = self._chat_payload(messages, kwargs)
        resp = self._client().chat.completions.create(**payload)
        if payload.get("stream"):
            return ChatResult(text=_collect_stream_text(resp), model=self.model_name, usage=None)
        return _chat_completion_to_result(resp, model_name=self.model_name)

    def batch_chat_with_meta(
        self,
        messages_batch: list[list[dict[str, object]]],
        *,
        max_concurrency: int = 16,
        max_retries: int = 6,
        retry_base_seconds: float = 1.0,
        **kwargs: Any,
    ) -> list[ChatResult]:
        if not self.supports_async_batch or bool(kwargs.get("stream", self.stream)):
            return [self.chat_with_meta(messages, **kwargs) for messages in messages_batch]
        return asyncio.run(
            self._batch_chat_with_meta_async(
                messages_batch,
                max_concurrency=max_concurrency,
                max_retries=max_retries,
                retry_base_seconds=retry_base_seconds,
                **kwargs,
            )
        )

    async def _batch_chat_with_meta_async(
        self,
        messages_batch: list[list[dict[str, object]]],
        *,
        max_concurrency: int,
        max_retries: int,
        retry_base_seconds: float,
        **kwargs: Any,
    ) -> list[ChatResult]:
        client = self._async_client()
        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def call_one(messages: list[dict[str, object]]) -> ChatResult:
            last_err: Exception | None = None
            payload = self._chat_payload(messages, kwargs)
            for attempt in range(max(1, int(max_retries))):
                try:
                    async with sem:
                        resp = await client.chat.completions.create(**payload)
                    return _chat_completion_to_result(resp, model_name=self.model_name)
                except Exception as exc:
                    last_err = exc
                    if attempt >= max(1, int(max_retries)) - 1:
                        break
                    sleep_s = max(0.0, float(retry_base_seconds)) * (2**attempt) + random.random() * 0.25
                    await asyncio.sleep(sleep_s)
            if last_err is not None:
                raise last_err
            raise RuntimeError("Unknown failure in async OpenAI batch call.")

        try:
            return await asyncio.gather(*(call_one(messages) for messages in messages_batch))
        finally:
            close = getattr(client, "close", None)
            if close is not None:
                maybe_awaitable = close()
                if hasattr(maybe_awaitable, "__await__"):
                    await maybe_awaitable

    def _chat_payload(self, messages: list[dict[str, object]], kwargs: dict[str, Any]) -> dict[str, Any]:
        cfg = DEFAULT_OPENAI_MODEL
        temperature = kwargs.get("temperature", cfg.temperature)
        top_p = kwargs.get("top_p", cfg.top_p)
        max_tokens = kwargs.get("max_tokens", cfg.max_tokens)
        stop = kwargs.get("stop", None)
        reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
        extra_body = kwargs.get("extra_body", self.extra_body)
        stream = bool(kwargs.get("stream", self.stream))
        tools = kwargs.get("tools", None)
        tool_choice = kwargs.get("tool_choice", None)
        parallel_tool_calls = kwargs.get("parallel_tool_calls", None)
        if reasoning_effort is None and _uses_max_completion_tokens(self.model_name):
            reasoning_effort = cfg.reasoning_effort

        payload = {
            "model": self.model_name,
            "messages": sanitize_chat_messages(messages),
        }
        if _supports_sampling_controls(self.model_name):
            payload["temperature"] = temperature
            payload["top_p"] = top_p
        if _uses_max_completion_tokens(self.model_name):
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens
        if stop:
            payload["stop"] = stop
        if reasoning_effort:
            payload["reasoning_effort"] = str(reasoning_effort)
        if extra_body:
            payload["extra_body"] = dict(extra_body)
        if stream:
            payload["stream"] = True
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = bool(parallel_tool_calls)
        return payload


def _dict_get(obj: object, key: str, default: object = None) -> object:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_tool_calls(raw_tool_calls: object) -> list[dict[str, object]]:
    if not raw_tool_calls:
        return []
    normalized: list[dict[str, object]] = []
    for raw_call in raw_tool_calls:  # type: ignore[operator]
        call_id = _dict_get(raw_call, "id", "")
        call_type = _dict_get(raw_call, "type", "function")
        function = _dict_get(raw_call, "function", None)
        name = _dict_get(function, "name", "")
        arguments = _dict_get(function, "arguments", "{}")
        normalized.append(
            {
                "id": str(call_id),
                "type": str(call_type or "function"),
                "function": {
                    "name": str(name),
                    "arguments": str(arguments or "{}"),
                },
            }
        )
    return normalized


def _chat_completion_to_result(resp: object, *, model_name: str) -> ChatResult:
    choice = list(getattr(resp, "choices", []))[0]
    message = getattr(choice, "message", None)
    text = getattr(message, "content", None) or ""
    usage = None
    if getattr(resp, "usage", None) is not None:
        usage = ChatUsage(
            input_tokens=getattr(resp.usage, "prompt_tokens", None),
            output_tokens=getattr(resp.usage, "completion_tokens", None),
            total_tokens=getattr(resp.usage, "total_tokens", None),
        )

    metadata: dict[str, Any] = {}
    tool_calls = _normalize_tool_calls(getattr(message, "tool_calls", None))
    if tool_calls:
        metadata["tool_calls"] = tool_calls
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason is not None:
        metadata["finish_reason"] = finish_reason

    return ChatResult(text=text, model=model_name, usage=usage, metadata=metadata or None)


def _collect_stream_text(response: object) -> str:
    parts: list[str] = []
    for chunk in response:  # type: ignore[operator]
        choices = _dict_get(chunk, "choices", []) or []
        if not choices:
            continue
        first_choice = list(choices)[0]
        delta = _dict_get(first_choice, "delta", None)
        content = _dict_get(delta, "content", None)
        if content is not None:
            parts.append(str(content))
    return "".join(parts)
