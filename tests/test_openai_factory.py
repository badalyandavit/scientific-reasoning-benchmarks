from __future__ import annotations

from types import SimpleNamespace

from src.models.client_factory import build_llm_client, split_model_provider_prefix
from src.models.openai_client import OpenAIClient
from src.models.openai_factory import OpenAIClientConfig, ThreadLocalOpenAIClientFactory
from src.retrieval.embedder import OpenAIEmbedder


class FakeOpenAI:
    instances: list["FakeOpenAI"] = []
    next_tool_calls: list[object] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.chat_calls: list[dict[str, object]] = []
        self.embedding_calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))
        self.embeddings = SimpleNamespace(create=self._create_embedding)
        FakeOpenAI.instances.append(self)

    def _create_chat_completion(self, **kwargs):
        self.chat_calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="A"))]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="B"))]),
                ]
            )
        tool_calls = FakeOpenAI.next_tool_calls
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None if tool_calls else "A", tool_calls=tool_calls or None),
                    finish_reason="tool_calls" if tool_calls else "stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
        )

    def _create_embedding(self, **kwargs):
        self.embedding_calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 2.0, 3.0])])


class FakeAsyncOpenAI:
    instances: list["FakeAsyncOpenAI"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.chat_calls: list[dict[str, object]] = []
        self.active = 0
        self.max_active = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))
        FakeAsyncOpenAI.instances.append(self)

    async def _create_chat_completion(self, **kwargs):
        import asyncio

        self.chat_calls.append(kwargs)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.001)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="A", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
            )
        finally:
            self.active -= 1

    async def close(self) -> None:
        pass


def test_openai_factory_reuses_one_sdk_client_for_chat_and_embeddings(tmp_path) -> None:
    FakeOpenAI.instances = []
    factory = ThreadLocalOpenAIClientFactory(
        OpenAIClientConfig(api_key="test-key", base_url="https://example.test", timeout_s=12.0),
        client_cls=FakeOpenAI,
    )
    chat_client = OpenAIClient(model_name="chat-model", openai_factory=factory)
    embedder = OpenAIEmbedder(
        model="embedding-model",
        cache_path=str(tmp_path / "embeddings.jsonl"),
        openai_factory=factory,
    )

    chat_result = chat_client.chat_with_meta([{"role": "user", "content": "hello"}])
    embedding = embedder.embed("alpha")
    cached_embedding = embedder.embed("alpha")

    assert chat_result.text == "A"
    assert embedding == [1.0, 2.0, 3.0]
    assert cached_embedding == [1.0, 2.0, 3.0]
    assert len(FakeOpenAI.instances) == 1
    assert FakeOpenAI.instances[0].kwargs == {
        "api_key": "test-key",
        "base_url": "https://example.test",
        "timeout": 12.0,
    }
    assert len(FakeOpenAI.instances[0].chat_calls) == 1
    assert len(FakeOpenAI.instances[0].embedding_calls) == 1


def test_openai_client_uses_max_completion_tokens_for_gpt5_family() -> None:
    FakeOpenAI.instances = []
    factory = ThreadLocalOpenAIClientFactory(
        OpenAIClientConfig(api_key="test-key"),
        client_cls=FakeOpenAI,
    )
    client = OpenAIClient(model_name="gpt-5.4-mini", openai_factory=factory)

    client.chat_with_meta([{"role": "user", "content": "hello"}], max_tokens=8)

    call = FakeOpenAI.instances[0].chat_calls[0]
    assert call["max_completion_tokens"] == 8
    assert call["reasoning_effort"] == "medium"
    assert "max_tokens" not in call
    assert "temperature" not in call
    assert "top_p" not in call


def test_openai_client_allows_reasoning_effort_override() -> None:
    FakeOpenAI.instances = []
    factory = ThreadLocalOpenAIClientFactory(
        OpenAIClientConfig(api_key="test-key"),
        client_cls=FakeOpenAI,
    )
    client = OpenAIClient(model_name="gpt-5.4-mini", openai_factory=factory, reasoning_effort="low")

    client.chat_with_meta([{"role": "user", "content": "hello"}], max_tokens=8, reasoning_effort="high")

    call = FakeOpenAI.instances[0].chat_calls[0]
    assert call["reasoning_effort"] == "high"


def test_openai_client_forwards_tools_and_extracts_tool_calls() -> None:
    FakeOpenAI.instances = []
    FakeOpenAI.next_tool_calls = [
        SimpleNamespace(
            id="call_1",
            type="function",
            function=SimpleNamespace(name="calculator", arguments='{"expression":"2+2"}'),
        )
    ]
    factory = ThreadLocalOpenAIClientFactory(
        OpenAIClientConfig(api_key="test-key"),
        client_cls=FakeOpenAI,
    )
    client = OpenAIClient(model_name="gpt-4.1-mini", openai_factory=factory)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Calculate",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    ]

    result = client.chat_with_meta(
        [{"role": "user", "content": "hello"}],
        tools=tools,
        tool_choice="auto",
        parallel_tool_calls=False,
    )

    FakeOpenAI.next_tool_calls = []
    call = FakeOpenAI.instances[0].chat_calls[0]
    assert call["tools"] == tools
    assert call["tool_choice"] == "auto"
    assert call["parallel_tool_calls"] is False
    assert result.text == ""
    assert result.metadata["finish_reason"] == "tool_calls"
    assert result.metadata["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression":"2+2"}'},
        }
    ]


def test_openai_client_supports_extra_body_and_streaming() -> None:
    FakeOpenAI.instances = []
    factory = ThreadLocalOpenAIClientFactory(
        OpenAIClientConfig(api_key="test-key"),
        client_cls=FakeOpenAI,
    )
    client = OpenAIClient(
        model_name="deepseek-ai/deepseek-v4-pro",
        openai_factory=factory,
        extra_body={"chat_template_kwargs": {"thinking": False}},
        stream=True,
    )

    result = client.chat_with_meta([{"role": "user", "content": "hello"}], max_tokens=8)

    call = FakeOpenAI.instances[0].chat_calls[0]
    assert result.text == "AB"
    assert call["stream"] is True
    assert call["extra_body"] == {"chat_template_kwargs": {"thinking": False}}
    assert call["max_tokens"] == 8


def test_openai_client_async_batch_uses_semaphore_and_preserves_order() -> None:
    FakeAsyncOpenAI.instances = []
    factory = ThreadLocalOpenAIClientFactory(
        OpenAIClientConfig(api_key="test-key"),
        client_cls=FakeOpenAI,
    )
    client = OpenAIClient(
        model_name="gpt-4.1-mini",
        openai_factory=factory,
        async_batch=True,
        async_client_cls=FakeAsyncOpenAI,
    )

    results = client.batch_chat_with_meta(
        [[{"role": "user", "content": f"hello {idx}"}] for idx in range(5)],
        max_concurrency=2,
        max_tokens=8,
    )

    async_instance = FakeAsyncOpenAI.instances[0]
    assert [result.text for result in results] == ["A", "A", "A", "A", "A"]
    assert len(async_instance.chat_calls) == 5
    assert async_instance.max_active <= 2
    assert all(call["max_tokens"] == 8 for call in async_instance.chat_calls)


def test_openai_provider_enables_async_batch_by_default(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    client = build_llm_client(model_name="openai:gpt-4.1-mini")

    assert isinstance(client, OpenAIClient)
    assert client.supports_async_batch is True


def test_nim_provider_uses_openai_compatible_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nim-key")
    provider, model = split_model_provider_prefix("nim:deepseek-ai/deepseek-v4-pro")

    client = build_llm_client(model_name="nim:deepseek-ai/deepseek-v4-pro", nim_stream=True)

    assert provider == "nvidia_nim"
    assert model == "deepseek-ai/deepseek-v4-pro"
    assert isinstance(client, OpenAIClient)
    assert client.model_name == "deepseek-ai/deepseek-v4-pro"
    assert client.stream is True
    assert client.supports_async_batch is False
    assert client.extra_body == {"chat_template_kwargs": {"thinking": False}}
    assert client.openai_factory._client_kwargs["api_key"] == "test-nim-key"
    assert client.openai_factory._client_kwargs["base_url"] == "https://integrate.api.nvidia.com/v1"


def test_nim_provider_does_not_send_thinking_body_to_llama_by_default(monkeypatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nim-key")

    client = build_llm_client(model_name="nim:meta/llama-3.1-8b-instruct")

    assert isinstance(client, OpenAIClient)
    assert client.model_name == "meta/llama-3.1-8b-instruct"
    assert client.supports_async_batch is False
    assert client.extra_body == {}


def test_openai_factory_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    try:
        ThreadLocalOpenAIClientFactory(OpenAIClientConfig(), client_cls=FakeOpenAI)
    except RuntimeError as exc:
        assert "OPENAI_API_KEY" in str(exc)
    else:
        raise AssertionError("Expected missing API key to raise")
