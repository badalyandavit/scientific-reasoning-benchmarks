from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.orchestration.metrics import merge_tool_metrics
from src.utils.choices import parse_choice_label
from src.utils.text import normalize_answer_text


def _message_text(messages: list[dict[str, object]]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "\n".join(parts)


def _infer_label_space(messages: list[dict[str, object]]) -> list[str]:
    text = _message_text(messages)
    match = re.search(r"from:\s*([A-Za-z0-9,\s]+)", text, flags=re.IGNORECASE)
    if match is None:
        return []
    labels = [item.strip() for item in match.group(1).split(",") if item.strip()]
    return [label for label in labels if re.fullmatch(r"[A-Za-z0-9]+", label)]


def _vote_key(text: str, label_space: list[str]) -> str:
    label = parse_choice_label(text, label_space) if label_space else None
    if label is not None:
        return f"label:{label}"
    normalized = normalize_answer_text(text)
    return f"answer:{normalized}" if normalized else "answer:"


def _combined_usage(results: list[ChatResult]) -> ChatUsage | None:
    usages = [result.usage for result in results if result.usage is not None]
    if not usages:
        return None
    input_tokens = sum(int(usage.input_tokens or 0) for usage in usages)
    output_tokens = sum(int(usage.output_tokens or 0) for usage in usages)
    total_tokens = sum(
        int(usage.total_tokens if usage.total_tokens is not None else (usage.input_tokens or 0) + (usage.output_tokens or 0))
        for usage in usages
    )
    return ChatUsage(input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens)


@dataclass
class SelfConsistencyClient(BaseLLMClient):
    inner: BaseLLMClient
    samples: int = 5
    temperature: float = 0.7
    top_p: float | None = None

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        sample_count = max(1, int(self.samples))
        sample_kwargs = dict(kwargs)
        sample_kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            sample_kwargs["top_p"] = self.top_p

        results = [self.inner.chat_with_meta(messages, **sample_kwargs) for _ in range(sample_count)]
        label_space = _infer_label_space(messages)
        keys = [_vote_key(result.text, label_space) for result in results]
        counts = Counter(keys)
        first_index = {key: keys.index(key) for key in counts}
        winner_key = max(counts, key=lambda key: (counts[key], -first_index[key]))
        winner = results[first_index[winner_key]]

        metadata = dict(winner.metadata or {})
        merged_tool_metrics = merge_tool_metrics(
            [(result.metadata or {}).get("tool_metrics") if result.metadata else None for result in results]
        )
        if merged_tool_metrics is not None:
            metadata["tool_metrics"] = merged_tool_metrics
        metadata["self_consistency"] = {
            "samples": sample_count,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "winner_key": winner_key,
            "winner_votes": counts[winner_key],
            "vote_share": counts[winner_key] / sample_count,
            "votes": dict(sorted(counts.items())),
            "sample_keys": keys,
        }
        return ChatResult(
            text=winner.text,
            model=winner.model or getattr(self.inner, "model_name", None),
            usage=_combined_usage(results),
            metadata=metadata,
        )
