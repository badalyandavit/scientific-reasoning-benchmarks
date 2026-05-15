from __future__ import annotations

from typing import Any

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.models.least_to_most import LeastToMostClient


class SequenceClient(BaseLLMClient):
    model_name = "sequence-model"

    def __init__(self, outputs: list[str], metadata: list[dict[str, Any] | None] | None = None) -> None:
        self.outputs = list(outputs)
        self.metadata = list(metadata or [None for _ in outputs])
        self.calls: list[tuple[list[dict[str, object]], dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        self.calls.append((messages, dict(kwargs)))
        text = self.outputs.pop(0)
        return ChatResult(
            text=text,
            model=self.model_name,
            usage=ChatUsage(input_tokens=3, output_tokens=2, total_tokens=5),
            metadata=self.metadata[len(self.calls) - 1],
        )


def test_least_to_most_decomposes_solves_sequentially_and_finishes() -> None:
    inner = SequenceClient(
        [
            '{"subproblems": ["Compute 2 + 2.", "Map the result to the answer option."]}',
            "2 + 2 = 4.",
            "4 matches option A.",
            "A",
        ]
    )
    client = LeastToMostClient(
        inner=inner,
        max_subproblems=3,
        decomposition_max_tokens=128,
        subproblem_max_tokens=64,
        final_max_tokens=8,
    )

    result = client.chat_with_meta(
        [
            {"role": "system", "content": "Return only A or B."},
            {"role": "user", "content": "What is 2 + 2?\n\nA. 4\nB. 5\n\nAnswer:"},
        ],
        max_tokens=32,
        temperature=0.0,
    )

    assert result.text == "A"
    assert result.usage == ChatUsage(input_tokens=12, output_tokens=8, total_tokens=20)
    assert [kwargs["max_tokens"] for _, kwargs in inner.calls] == [128, 64, 64, 8]
    assert "Previously solved subproblems:\n[none]" in str(inner.calls[1][0][1]["content"])
    assert "2 + 2 = 4." in str(inner.calls[2][0][1]["content"])
    assert "Return only A or B." == inner.calls[-1][0][0]["content"]

    assert result.metadata is not None
    trace = result.metadata["least_to_most"]
    assert trace["subproblems"] == ["Compute 2 + 2.", "Map the result to the answer option."]
    assert trace["solved_subproblems"][0]["answer"] == "2 + 2 = 4."
    assert trace["calls"] == 4


def test_least_to_most_parses_numbered_decomposition() -> None:
    inner = SequenceClient(
        [
            "1. Identify the relevant fact.\n2. Select the option label.",
            "The relevant fact is alpha.",
            "Alpha maps to B.",
            "B",
        ]
    )
    client = LeastToMostClient(inner=inner, max_subproblems=5)

    result = client.chat_with_meta([{"role": "user", "content": "Alpha means which option?\n\nAnswer:"}])

    assert result.text == "B"
    assert result.metadata is not None
    assert result.metadata["least_to_most"]["subproblems"] == [
        "Identify the relevant fact.",
        "Select the option label.",
    ]


def test_least_to_most_merges_tool_metrics_across_inner_calls() -> None:
    inner = SequenceClient(
        [
            '{"subproblems": ["Compute exactly."]}',
            "The exact value is 4.",
            "A",
        ],
        metadata=[
            None,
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
            {
                "tool_metrics": {
                    "total_calls": 1,
                    "success_calls": 0,
                    "error_calls": 0,
                    "skipped_calls": 1,
                    "used_any": False,
                    "tool_time_s": 0.0,
                    "by_name": {"python": {"count": 1, "success": 0, "error": 0, "skipped": 1, "time_s": 0.0}},
                }
            },
        ],
    )
    client = LeastToMostClient(inner=inner, max_subproblems=2)

    result = client.chat_with_meta([{"role": "user", "content": "What is 2 + 2?\n\nAnswer:"}])

    assert result.metadata is not None
    metrics = result.metadata["tool_metrics"]
    assert metrics["total_calls"] == 2
    assert metrics["success_calls"] == 1
    assert metrics["skipped_calls"] == 1
    assert metrics["by_name"]["calculator"]["count"] == 1
    assert metrics["by_name"]["python"]["skipped"] == 1
