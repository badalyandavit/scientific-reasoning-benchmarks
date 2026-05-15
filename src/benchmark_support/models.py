from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models.openai_factory import OpenAIClientConfig, ThreadLocalOpenAIClientFactory

from .schemas import ModelResponse, QueryExample, Usage
from src.utils.text import sanitize_transport_text


class BaseModelClient(ABC):
    @abstractmethod
    def generate(self, *, model_name: str, prompt: str, example: QueryExample | None = None, stage: str = "") -> ModelResponse:
        raise NotImplementedError


@dataclass(slots=True)
class OpenAIModelClient(BaseModelClient):
    api_key: str | None = None
    base_url: str | None = None
    timeout_s: float | None = None
    seed: int | None = None
    max_retries: int = 2
    retry_backoff_s: float = 2.0
    openai_factory: ThreadLocalOpenAIClientFactory | None = None

    def __post_init__(self) -> None:
        if self.openai_factory is None:
            self.openai_factory = ThreadLocalOpenAIClientFactory(
                OpenAIClientConfig(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout_s=self.timeout_s,
                )
            )

    def _client(self) -> Any:
        if self.openai_factory is None:
            raise RuntimeError("OpenAI client factory was not initialized.")
        return self.openai_factory.client()

    def _transport_text(self, text: str, *, ascii_safe: bool = False) -> str:
        sanitized = sanitize_transport_text(text)
        if not ascii_safe:
            return sanitized
        # Some rare prompts still trigger transport-layer JSON parse errors.
        # On retry, force an ASCII-safe representation instead of changing the
        # experiment logic or dropping the request entirely.
        return sanitized.encode("ascii", "backslashreplace").decode("ascii")

    def _media_data_url(self, path: str, mime_type: str | None) -> str | None:
        media_path = Path(path)
        if not media_path.exists() or not media_path.is_file():
            return None
        guessed_type = mime_type or mimetypes.guess_type(media_path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(media_path.read_bytes()).decode("ascii")
        return f"data:{guessed_type};base64,{encoded}"

    def _user_content(self, prompt: str, example: QueryExample | None, *, ascii_safe: bool = False) -> str | list[dict[str, object]]:
        prompt_text = self._transport_text(prompt, ascii_safe=ascii_safe)
        if example is None or not example.media:
            return prompt_text

        content: list[dict[str, object]] = [{"type": "text", "text": prompt_text}]
        for index, media in enumerate(example.media, start=1):
            if media.kind != "image":
                continue
            image_url = media.url
            if not image_url and media.path:
                image_url = self._media_data_url(media.path, media.mime_type)
            if not image_url:
                continue
            content.append({"type": "image_url", "image_url": {"url": image_url}})
            caption = str(media.caption).strip()
            if caption:
                content.append(
                    {
                        "type": "text",
                        "text": self._transport_text(f"Attached image {index} caption: {caption}", ascii_safe=ascii_safe),
                    }
                )
        return content if len(content) > 1 else prompt_text

    def _request_messages(
        self,
        prompt: str,
        stage: str,
        *,
        example: QueryExample | None = None,
        ascii_safe: bool = False,
    ) -> list[dict[str, object]]:
        return [
            {"role": "system", "content": self._transport_text(self._system_prompt(stage), ascii_safe=ascii_safe)},
            {"role": "user", "content": self._user_content(prompt, example, ascii_safe=ascii_safe)},
        ]

    @staticmethod
    def _is_invalid_json_body_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return "could not parse the json body of your request" in text or "json body of your request" in text

    @staticmethod
    def _is_retryable_exception(exc: Exception) -> bool:
        retryable_names = {
            "APITimeoutError",
            "APIConnectionError",
            "RateLimitError",
            "InternalServerError",
            "ReadTimeout",
            "ConnectTimeout",
            "RemoteProtocolError",
            "PoolTimeout",
        }
        if any(cls.__name__ in retryable_names for cls in type(exc).__mro__):
            return True
        text = str(exc).lower()
        retryable_fragments = (
            "timed out",
            "timeout",
            "temporarily unavailable",
            "connection error",
            "server disconnected",
            "rate limit",
            "too many requests",
            "connection reset",
            "remote protocol",
        )
        return any(fragment in text for fragment in retryable_fragments)

    def _system_prompt(self, stage: str) -> str:
        return (
            "You are grading a candidate answer against a benchmark reference. "
            "Respond with strict JSON only: {\"score\": number_between_0_and_1, "
            "\"correct\": boolean, \"matched_reference\": string_or_null, \"explanation\": string}."
        )

    def _extract_text(self, response: Any) -> str:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return "{}"

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                    continue
                text_value = getattr(block, "text", None)
                if isinstance(text_value, str):
                    parts.append(text_value)
                    continue
                nested_text = getattr(text_value, "value", None)
                if isinstance(nested_text, str):
                    parts.append(nested_text)
            if parts:
                return "\n".join(parts)
        return str(content) if content is not None else "{}"

    def _extract_usage(self, response: Any) -> Usage:
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return Usage(input_tokens=input_tokens, output_tokens=output_tokens)

    def _parse_payload(self, text: str) -> dict[str, object]:
        stripped = text.strip()
        if not stripped:
            return {}
        try:
            payload = json.loads(stripped)
            return payload if isinstance(payload, dict) else {}
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if not match:
            return {}
        try:
            payload = json.loads(match.group(0))
            return payload if isinstance(payload, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _coerce_score(self, value: object, default: float = 0.5) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError):
            score = default
        return max(0.0, min(1.0, score))

    def _clean_text(self, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _coerce_response_payload(self, payload: dict[str, object]) -> dict[str, object]:
        score = self._coerce_score(payload.get("score", 0.0), default=0.0)
        correct = payload.get("correct")
        return {
            "score": round(score, 4),
            "correct": bool(correct) if isinstance(correct, bool) else score >= 0.5,
            "matched_reference": self._clean_text(payload.get("matched_reference")),
            "explanation": self._clean_text(payload.get("explanation")) or "No explanation provided.",
        }

    def generate(self, *, model_name: str, prompt: str, example: QueryExample | None = None, stage: str = "") -> ModelResponse:
        if stage != "judge_model_score":
            raise ValueError("OpenAIModelClient in benchmark_support only supports stage='judge_model_score'.")

        def _request_kwargs(*, ascii_safe: bool = False) -> dict[str, object]:
            request_kwargs: dict[str, object] = {
                "model": model_name,
                "messages": self._request_messages(prompt, stage, example=example, ascii_safe=ascii_safe),
            }
            if self.seed is not None:
                request_kwargs["seed"] = self.seed
            return request_kwargs

        def _request_once(*, ascii_safe: bool = False) -> Any:
            request_kwargs = _request_kwargs(ascii_safe=ascii_safe)
            try:
                return client.chat.completions.create(
                    **request_kwargs,
                    response_format={"type": "json_object"},
                )
            except Exception as exc:
                if self._is_invalid_json_body_error(exc) and not ascii_safe:
                    return _request_once(ascii_safe=True)
                if "response_format" not in str(exc):
                    raise
                return client.chat.completions.create(**request_kwargs)

        start = time.perf_counter()
        client = self._client()
        max_attempts = max(1, int(self.max_retries) + 1)
        response: Any | None = None
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                response = _request_once()
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt >= max_attempts - 1 or not self._is_retryable_exception(exc):
                    raise
                backoff_s = max(0.0, float(self.retry_backoff_s)) * (2**attempt)
                if backoff_s > 0.0:
                    time.sleep(backoff_s)
        if response is None:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("Model request failed without returning a response.")

        latency = time.perf_counter() - start
        raw_text = self._extract_text(response)
        parsed_payload = self._parse_payload(raw_text)
        coerced_payload = self._coerce_response_payload(parsed_payload)
        return ModelResponse(
            text=json.dumps(coerced_payload),
            usage=self._extract_usage(response),
            latency_s=latency,
            metadata={"raw_text": raw_text},
        )
