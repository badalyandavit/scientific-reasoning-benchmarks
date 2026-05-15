from __future__ import annotations

from typing import Any

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.models.self_consistency import SelfConsistencyClient


class SequenceClient(BaseLLMClient):
    model_name = "sequence-model"

    def __init__(self, outputs: list[str], metadata: list[dict[str, Any] | None] | None = None) -> None:
        self.outputs = outputs
        self.metadata = metadata or [None for _ in outputs]
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        self.calls.append(kwargs)
        idx = len(self.calls) - 1
        return ChatResult(
            text=self.outputs[idx],
            model=self.model_name,
            usage=ChatUsage(input_tokens=2, output_tokens=1, total_tokens=3),
            metadata=self.metadata[idx],
        )


def test_self_consistency_votes_by_choice_label_and_sums_usage() -> None:
    inner = SequenceClient(["B", "Answer: A", "A"])
    client = SelfConsistencyClient(inner=inner, samples=3, temperature=0.8, top_p=0.95)
    messages = [
        {"role": "system", "content": "After Answer:, respond with a single option label from: A, B."},
        {"role": "user", "content": "2 + 2?\n\nAnswer:"},
    ]

    result = client.chat_with_meta(messages, max_tokens=4, temperature=0.0)

    assert result.text == "Answer: A"
    assert result.usage == ChatUsage(input_tokens=6, output_tokens=3, total_tokens=9)
    assert [call["temperature"] for call in inner.calls] == [0.8, 0.8, 0.8]
    assert [call["top_p"] for call in inner.calls] == [0.95, 0.95, 0.95]
    assert result.metadata is not None
    assert result.metadata["self_consistency"]["votes"] == {"label:A": 2, "label:B": 1}
    assert result.metadata["self_consistency"]["winner_key"] == "label:A"


def test_self_consistency_votes_by_normalized_short_answer() -> None:
    inner = SequenceClient(["42 percent", "42%", "41"])
    client = SelfConsistencyClient(inner=inner, samples=3)

    result = client.chat_with_meta([{"role": "user", "content": "Return the final answer."}])

    assert result.text == "42 percent"
    assert result.metadata is not None
    assert result.metadata["self_consistency"]["votes"]["answer:42%"] == 2


def test_self_consistency_merges_tool_metrics_across_samples() -> None:
    inner = SequenceClient(
        ["A", "B", "A"],
        metadata=[
            {
                "tool_metrics": {
                    "total_calls": 1,
                    "success_calls": 1,
                    "error_calls": 0,
                    "skipped_calls": 0,
                    "used_any": True,
                    "tool_time_s": 0.1,
                    "by_name": {"calculator": {"count": 1, "success": 1, "error": 0, "skipped": 0, "time_s": 0.1}},
                }
            },
            None,
            {
                "tool_metrics": {
                    "total_calls": 2,
                    "success_calls": 1,
                    "error_calls": 1,
                    "skipped_calls": 0,
                    "used_any": True,
                    "tool_time_s": 0.2,
                    "by_name": {"python": {"count": 2, "success": 1, "error": 1, "skipped": 0, "time_s": 0.2}},
                }
            },
        ],
    )
    client = SelfConsistencyClient(inner=inner, samples=3)

    result = client.chat_with_meta(
        [{"role": "system", "content": "Return a label from: A, B."}, {"role": "user", "content": "Question?"}]
    )

    assert result.metadata is not None
    metrics = result.metadata["tool_metrics"]
    assert metrics["total_calls"] == 3
    assert metrics["success_calls"] == 2
    assert metrics["error_calls"] == 1
    assert metrics["by_name"]["calculator"]["count"] == 1
    assert metrics["by_name"]["python"]["count"] == 2
