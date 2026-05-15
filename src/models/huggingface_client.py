from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any, Literal

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage, sanitize_chat_messages

HuggingFaceBackend = Literal["hub", "local"]


def _token_from_env() -> str | None:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")

    parts: list[str] = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(str(block["text"]))
            continue
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
            continue
        nested_value = getattr(text, "value", None)
        if isinstance(nested_value, str):
            parts.append(nested_value)
    return "\n".join(part for part in parts if part).strip()


def _messages_to_prompt(messages: list[dict[str, object]]) -> str:
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip() or "user"
        content = _content_to_text(message.get("content", ""))
        if content:
            lines.append(f"{role.title()}: {content}")
    lines.append("Assistant:")
    return "\n\n".join(lines)


def _extract_text_from_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(str(block["text"]))
                elif isinstance(block.get("content"), str):
                    parts.append(str(block["content"]))
                continue
            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
                continue
            nested_value = getattr(text, "value", None)
            if isinstance(nested_value, str):
                parts.append(nested_value)
        return "\n".join(part for part in parts if part).strip()
    return str(content) if content is not None else ""


def _dict_get(obj: object, key: str, default: object = None) -> object:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_chat_text(response: object) -> str:
    choices = _dict_get(response, "choices", []) or []
    if choices:
        first_choice = list(choices)[0]
        message = _dict_get(first_choice, "message", None)
        content = _dict_get(message, "content", None)
        if content is not None:
            return _extract_text_from_content(content)
        text = _dict_get(first_choice, "text", None)
        if text is not None:
            return str(text)

    generated_text = _dict_get(response, "generated_text", None)
    if generated_text is not None:
        return _extract_generated_text(generated_text)
    return str(response) if response is not None else ""


def _extract_generated_text(generated_text: object) -> str:
    if isinstance(generated_text, str):
        return generated_text
    if isinstance(generated_text, list):
        if generated_text and isinstance(generated_text[-1], dict):
            last = generated_text[-1]
            if last.get("role") == "assistant" and isinstance(last.get("content"), str):
                return str(last["content"])
        parts = [_extract_text_from_content(item) for item in generated_text]
        return "\n".join(part for part in parts if part).strip()
    return _extract_text_from_content(generated_text)


def _extract_pipeline_text(response: object, prompt: str) -> str:
    item = response
    if isinstance(response, list) and response:
        item = response[0]
    generated = _dict_get(item, "generated_text", item)
    text = _extract_generated_text(generated)
    if text.startswith(prompt):
        text = text[len(prompt) :]
    return text.strip()


def _apply_stop(text: str, stop: object) -> str:
    if not stop:
        return text
    stops = [stop] if isinstance(stop, str) else list(stop) if isinstance(stop, (list, tuple)) else []
    end = len(text)
    for token in stops:
        if not isinstance(token, str) or not token:
            continue
        idx = text.find(token)
        if idx >= 0:
            end = min(end, idx)
    return text[:end]


def _extract_usage(response: object) -> ChatUsage | None:
    usage = _dict_get(response, "usage", None)
    if usage is None:
        return None
    input_tokens = _dict_get(usage, "prompt_tokens", _dict_get(usage, "input_tokens", None))
    output_tokens = _dict_get(usage, "completion_tokens", _dict_get(usage, "output_tokens", None))
    total_tokens = _dict_get(usage, "total_tokens", None)
    return ChatUsage(
        input_tokens=int(input_tokens) if input_tokens is not None else None,
        output_tokens=int(output_tokens) if output_tokens is not None else None,
        total_tokens=int(total_tokens) if total_tokens is not None else None,
    )


def _count_tokens(pipe: object, text: str) -> int | None:
    tokenizer = getattr(pipe, "tokenizer", None)
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return None
    try:
        return len(encode(text))
    except Exception:
        return None


class HuggingFaceClient(BaseLLMClient):
    def __init__(
        self,
        model_name: str | None = None,
        *,
        backend: HuggingFaceBackend | str | None = None,
        provider: str | None = None,
        token: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
        device: str | int | None = None,
        device_map: str | dict[str, object] | None = None,
        dtype: str | None = None,
        trust_remote_code: bool = False,
        task: str = "text-generation",
        client_cls: Callable[..., Any] | None = None,
        pipeline_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("HF_MODEL_NAME")
        if not self.model_name:
            raise RuntimeError("HuggingFaceClient requires a model_name or HF_MODEL_NAME.")
        self.backend = str(backend or os.getenv("HF_BACKEND", "hub")).lower()
        if self.backend not in {"hub", "local"}:
            raise ValueError(f"Unsupported HuggingFace backend: {self.backend}")
        self.provider = provider or os.getenv("HF_INFERENCE_PROVIDER")
        self.token = token if token is not None else _token_from_env()
        self.base_url = base_url or os.getenv("HF_BASE_URL")
        self.timeout_s = timeout_s
        self.device = device
        self.device_map = device_map
        self.dtype = dtype
        self.trust_remote_code = bool(trust_remote_code)
        self.task = task
        self._client_cls = client_cls
        self._pipeline_factory = pipeline_factory
        self._thread_local = threading.local()

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        sanitized_messages = sanitize_chat_messages(messages)
        if self.backend == "local":
            return self._local_chat_with_meta(sanitized_messages, **kwargs)
        return self._hub_chat_with_meta(sanitized_messages, **kwargs)

    def _hub_client(self) -> Any:
        client = getattr(self._thread_local, "hub_client", None)
        if client is None:
            client_cls = self._client_cls
            if client_cls is None:
                try:
                    from huggingface_hub import InferenceClient
                except ImportError as exc:
                    raise RuntimeError(
                        "HuggingFace hub inference requested but package 'huggingface_hub' is not installed."
                    ) from exc
                client_cls = InferenceClient
            kwargs: dict[str, object] = {}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            else:
                kwargs["model"] = self.model_name
            if self.provider and not self.base_url:
                kwargs["provider"] = self.provider
            if self.token:
                kwargs["token"] = self.token
            if self.timeout_s is not None:
                kwargs["timeout"] = self.timeout_s
            client = client_cls(**kwargs)
            self._thread_local.hub_client = client
        return client

    def _pipeline(self) -> Any:
        pipe = getattr(self._thread_local, "pipeline", None)
        if pipe is None:
            pipeline_factory = self._pipeline_factory
            if pipeline_factory is None:
                try:
                    from transformers import pipeline
                except ImportError as exc:
                    raise RuntimeError(
                        "Local HuggingFace inference requested but package 'transformers' is not installed. "
                        "Install the hf-local extra or use backend='hub'."
                    ) from exc
                pipeline_factory = pipeline

            kwargs: dict[str, object] = {
                "task": self.task,
                "model": self.model_name,
                "trust_remote_code": self.trust_remote_code,
            }
            if self.token:
                kwargs["token"] = self.token
            if self.device is not None:
                kwargs["device"] = self.device
            if self.device_map is not None:
                kwargs["device_map"] = self.device_map
            if self.dtype is not None:
                kwargs["dtype"] = self.dtype
            pipe = pipeline_factory(**kwargs)
            self._thread_local.pipeline = pipe
        return pipe

    def _hub_chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        cfg_kwargs = self._generation_kwargs(kwargs, local=False)
        response = self._hub_client().chat_completion(
            messages=messages,
            model=self.model_name,
            **cfg_kwargs,
        )
        text = _apply_stop(_extract_chat_text(response), kwargs.get("stop")).strip()
        return ChatResult(
            text=text,
            model=self.model_name,
            usage=_extract_usage(response),
            metadata={
                "provider": "huggingface",
                "backend": "hub",
                "hf_provider": self.provider,
            },
        )

    def _local_chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        pipe = self._pipeline()
        prompt = _messages_to_prompt(messages)
        generation_kwargs = self._generation_kwargs(kwargs, local=True)
        try:
            response = pipe(messages, **generation_kwargs)
        except Exception:
            response = pipe(prompt, **generation_kwargs)
        text = _apply_stop(_extract_pipeline_text(response, prompt), kwargs.get("stop")).strip()
        input_tokens = _count_tokens(pipe, prompt)
        output_tokens = _count_tokens(pipe, text)
        usage = None
        if input_tokens is not None or output_tokens is not None:
            usage = ChatUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=(
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                ),
            )
        return ChatResult(
            text=text,
            model=self.model_name,
            usage=usage,
            metadata={
                "provider": "huggingface",
                "backend": "local",
            },
        )

    @staticmethod
    def _generation_kwargs(kwargs: dict[str, Any], *, local: bool) -> dict[str, object]:
        max_tokens = kwargs.get("max_tokens", None)
        temperature = kwargs.get("temperature", None)
        top_p = kwargs.get("top_p", None)
        stop = kwargs.get("stop", None)

        out: dict[str, object] = {}
        if max_tokens is not None:
            out["max_new_tokens" if local else "max_tokens"] = int(max_tokens)
        if local:
            out["return_full_text"] = False
            do_sample = temperature is not None and float(temperature) > 0.0
            out["do_sample"] = do_sample
            if do_sample:
                out["temperature"] = float(temperature)
                if top_p is not None:
                    out["top_p"] = float(top_p)
        else:
            if temperature is not None:
                out["temperature"] = float(temperature)
            if top_p is not None:
                out["top_p"] = float(top_p)
            if stop:
                out["stop"] = [stop] if isinstance(stop, str) else list(stop)
        return out
