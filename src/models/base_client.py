from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.utils.text import sanitize_transport_text


@dataclass(frozen=True)
class ChatUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str | None = None
    usage: ChatUsage | None = None
    metadata: dict[str, Any] | None = None


class BaseLLMClient(ABC):
    @abstractmethod
    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        raise NotImplementedError

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        text = self.chat(messages, **kwargs)
        return ChatResult(text=text)


def sanitize_chat_message(message: dict[str, object]) -> dict[str, object]:
    sanitized = dict(message)
    content = sanitized.get("content")
    if isinstance(content, str):
        sanitized["content"] = sanitize_transport_text(content)
        return sanitized
    if not isinstance(content, list):
        return sanitized

    sanitized_blocks: list[object] = []
    for block in content:
        if not isinstance(block, dict):
            sanitized_blocks.append(block)
            continue
        copied = dict(block)
        if copied.get("type") == "text" and isinstance(copied.get("text"), str):
            copied["text"] = sanitize_transport_text(str(copied["text"]))
        sanitized_blocks.append(copied)
    sanitized["content"] = sanitized_blocks
    return sanitized


def sanitize_chat_messages(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    return [sanitize_chat_message(message) for message in messages]
