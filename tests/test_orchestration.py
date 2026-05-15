from __future__ import annotations

from typing import Any

from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.orchestration.agent_client import AgentClient, FallbackClient
from src.orchestration.openai_tool_client import OpenAIToolClient
from src.orchestration.orchestrator import ToolOrchestrator
from src.orchestration.react_client import ReActClient
from src.orchestration.deterministic_tools import ToolRegistry
from src.orchestration.schemas import OrchestrationState, ToolResult
from src.orchestration.tool import Tool, ToolStage


class FakeClient(BaseLLMClient):
    def __init__(
        self,
        text: str = "answer",
        *,
        valid_meta: bool = True,
        usage: ChatUsage | None = None,
    ) -> None:
        self.text = text
        self.valid_meta = valid_meta
        self.usage = usage or ChatUsage(input_tokens=10, output_tokens=2, total_tokens=12)
        self.messages: list[list[dict[str, object]]] = []

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        self.messages.append(messages)
        metadata = {"valid_meta": True} if self.valid_meta else None
        return ChatResult(text=self.text, model="fake-model", usage=self.usage, metadata=metadata)


class SequenceClient(BaseLLMClient):
    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.messages: list[list[dict[str, object]]] = []

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        self.messages.append(messages)
        text = self.texts.pop(0)
        return ChatResult(
            text=text,
            model="sequence-model",
            usage=ChatUsage(input_tokens=4, output_tokens=2, total_tokens=6),
        )


class NativeToolSequenceClient(BaseLLMClient):
    def __init__(self, results: list[ChatResult]) -> None:
        self.results = list(results)
        self.calls: list[tuple[list[dict[str, object]], dict[str, object]]] = []

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        self.calls.append(([dict(message) for message in messages], dict(kwargs)))
        return self.results.pop(0)


class ContextTool(Tool):
    def __init__(
        self,
        name: str,
        *,
        stage: ToolStage = "pre",
        context: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> None:
        self.name = name
        self.stage = stage
        self.context = context
        self.usage = usage

    def run(self, state: OrchestrationState) -> ToolResult:
        if self.context:
            state.context_blocks.append(self.context)
        metadata: dict[str, object] = {}
        if self.usage is not None:
            metadata["usage"] = self.usage
        return ToolResult(name=self.name, success=True, output={"ran": self.name}, metadata=metadata)


def test_tool_orchestrator_builds_context_and_enforces_budget() -> None:
    client = FakeClient()
    orchestrator = ToolOrchestrator(
        client=client,
        tools=[
            ContextTool("first", context="retrieved context"),
            ContextTool("second", context="should not run"),
        ],
        max_tool_calls=1,
    )

    result = orchestrator.answer("What is alpha?")

    assert result.text == "answer"
    assert "retrieved context" in str(client.messages[0][1]["content"])
    assert "should not run" not in str(client.messages[0][1]["content"])
    tool_results = result.state.metadata["tool_results"]
    assert [tool.name for tool in tool_results] == ["first", "second"]
    assert tool_results[0].skipped is False
    assert tool_results[1].skipped is True
    assert tool_results[1].metadata["reason"] == "tool_budget"
    assert result.state.metadata["tool_calls_executed"] == 1


def test_agent_client_summarizes_tool_metrics_and_usage() -> None:
    client = FakeClient()
    orchestrator = ToolOrchestrator(
        client=client,
        tools=[
            ContextTool(
                "usage_tool",
                context="tool context",
                usage={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
            )
        ],
    )
    agent = AgentClient(orchestrator)

    result = agent.chat_with_meta(
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "question"},
        ]
    )

    assert result.text == "answer"
    assert result.usage == ChatUsage(input_tokens=13, output_tokens=6, total_tokens=19)
    metrics = result.metadata["tool_metrics"]
    assert metrics["total_calls"] == 1
    assert metrics["success_calls"] == 1
    assert metrics["by_name"]["usage_tool"]["count"] == 1
    assert metrics["tool_usage"] == {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}


def test_fallback_client_uses_fallback_when_validator_rejects_primary() -> None:
    primary = FakeClient(text="")
    fallback = FakeClient(text="fallback", usage=ChatUsage(input_tokens=2, output_tokens=1, total_tokens=3))
    client = FallbackClient(primary=primary, fallback=fallback)

    result = client.chat_with_meta([{"role": "user", "content": "question"}])

    assert result.text == "fallback"
    assert result.usage == ChatUsage(input_tokens=12, output_tokens=3, total_tokens=15)
    assert result.metadata["fallback_used"] is True
    assert result.metadata["primary_text"] == ""
    assert result.metadata["fallback_text"] == "fallback"


def test_react_client_executes_general_deterministic_tool_then_finishes() -> None:
    inner = SequenceClient(
        [
            '{"thought": "Need exact substring counts.", "action": "count_substring", "action_input": {"text": "alpha beta alpha", "substring": "alpha"}}',
            '{"thought": "The exact count is enough.", "action": "finish", "answer": "B"}',
        ]
    )
    client = ReActClient(inner=inner, max_steps=3)

    result = client.chat_with_meta(
        [
            {"role": "system", "content": "Return only A, B, C, or D."},
            {"role": "user", "content": "Which option has 3 words?\n\nAnswer:"},
        ]
    )

    assert result.text == "B"
    assert result.usage == ChatUsage(input_tokens=8, output_tokens=4, total_tokens=12)
    metrics = result.metadata["tool_metrics"]
    assert metrics["total_calls"] == 1
    assert metrics["success_calls"] == 1
    assert metrics["by_name"]["count_substring"]["count"] == 1
    assert result.metadata["react_trace"][0]["observation"]


def test_react_client_advertises_general_mmlu_tools() -> None:
    client = ReActClient(inner=SequenceClient(['{"action": "finish", "answer": "A"}']))

    tool_descriptions = client._tool_descriptions()

    for tool_name in [
        "retrieve",
        "python",
        "regex_extract",
        "count_substring",
        "set_compare",
        "json_query",
        "periodic_table_lookup",
        "molecular_weight",
        "codon_translate",
        "mendelian_cross",
        "truth_table",
        "unit_convert",
        "statistics_summary",
    ]:
        assert tool_name in tool_descriptions


def test_openai_tool_client_executes_native_tool_call_and_appends_tool_result() -> None:
    inner = NativeToolSequenceClient(
        [
            ChatResult(
                text="",
                model="native-model",
                usage=ChatUsage(input_tokens=5, output_tokens=1, total_tokens=6),
                metadata={
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "calculator", "arguments": '{"expression":"2+2"}'},
                        }
                    ]
                },
            ),
            ChatResult(
                text="A",
                model="native-model",
                usage=ChatUsage(input_tokens=7, output_tokens=1, total_tokens=8),
            ),
        ]
    )
    client = OpenAIToolClient(inner=inner, tool_registry=ToolRegistry(), max_steps=2)

    result = client.chat_with_meta([{"role": "user", "content": "What is 2+2?\n\nAnswer:"}])

    assert result.text == "A"
    assert result.usage == ChatUsage(input_tokens=12, output_tokens=2, total_tokens=14)
    first_kwargs = inner.calls[0][1]
    assert first_kwargs["tool_choice"] == "auto"
    assert any(tool["function"]["name"] == "calculator" for tool in first_kwargs["tools"])
    second_messages = inner.calls[1][0]
    assert second_messages[-2]["role"] == "assistant"
    assert second_messages[-2]["tool_calls"][0]["id"] == "call_1"
    assert second_messages[-1]["role"] == "tool"
    assert second_messages[-1]["tool_call_id"] == "call_1"
    assert '"result": "4"' in str(second_messages[-1]["content"])
    metrics = result.metadata["tool_metrics"]
    assert metrics["total_calls"] == 1
    assert metrics["success_calls"] == 1
    assert metrics["by_name"]["calculator"]["count"] == 1


def test_openai_tool_client_repairs_unparseable_no_tool_response_without_tools() -> None:
    inner = NativeToolSequenceClient(
        [
            ChatResult(
                text="Let's reason for a while but never provide the label.",
                model="native-model",
                usage=ChatUsage(input_tokens=5, output_tokens=128, total_tokens=133),
            ),
            ChatResult(
                text="C",
                model="native-model",
                usage=ChatUsage(input_tokens=9, output_tokens=1, total_tokens=10),
            ),
        ]
    )
    client = OpenAIToolClient(
        inner=inner,
        tool_registry=ToolRegistry(),
        max_steps=2,
        answer_validator=lambda text: text.strip() in {"A", "B", "C", "D"},
    )

    result = client.chat_with_meta([{"role": "user", "content": "Question\n\nAnswer:"}], max_tokens=128)

    assert result.text == "C"
    assert result.usage == ChatUsage(input_tokens=14, output_tokens=129, total_tokens=143)
    assert len(inner.calls) == 2
    assert "tools" in inner.calls[0][1]
    repair_kwargs = inner.calls[1][1]
    assert "tools" not in repair_kwargs
    assert "tool_choice" not in repair_kwargs
    assert repair_kwargs["max_tokens"] == 16
    assert inner.calls[1][0][-1]["role"] == "user"
    assert "Return only the final answer label" in str(inner.calls[1][0][-1]["content"])
    assert result.metadata["answer_repair"] == {"attempted": True, "used": True, "repair_valid": True}


def test_openai_tool_client_does_not_repair_valid_no_tool_response() -> None:
    inner = NativeToolSequenceClient(
        [
            ChatResult(
                text="B",
                model="native-model",
                usage=ChatUsage(input_tokens=5, output_tokens=1, total_tokens=6),
            ),
        ]
    )
    client = OpenAIToolClient(
        inner=inner,
        tool_registry=ToolRegistry(),
        answer_validator=lambda text: text.strip() in {"A", "B", "C", "D"},
    )

    result = client.chat_with_meta([{"role": "user", "content": "Question\n\nAnswer:"}], max_tokens=128)

    assert result.text == "B"
    assert len(inner.calls) == 1
    assert "answer_repair" not in result.metadata


def test_openai_tool_client_orders_default_tools_before_optional_retrieval() -> None:
    client = OpenAIToolClient(
        inner=NativeToolSequenceClient([]),
        retrieval_tool=object(),  # type: ignore[arg-type]
        tool_registry=ToolRegistry(),
    )

    names = [str(tool["function"]["name"]) for tool in client._tool_specs()]

    assert names[0] == "calculator"
    assert names[1] == "python"
    assert "gcd" in names[2:]
    assert names[-1] == "retrieve"
