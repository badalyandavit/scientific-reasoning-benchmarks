from __future__ import annotations

from types import SimpleNamespace

from src.eval.runtime import build_base_client, build_strategy_clients
from src.models.client_factory import build_llm_client, split_model_provider_prefix
from src.models.huggingface_client import HuggingFaceClient
from src.models.self_consistency import SelfConsistencyClient


class FakeInferenceClient:
    instances: list["FakeInferenceClient"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.calls: list[dict[str, object]] = []
        FakeInferenceClient.instances.append(self)

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hf answer"))],
            usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6),
        )


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[object, dict[str, object]]] = []
        self.tokenizer = SimpleNamespace(encode=lambda text: text.split())

    def __call__(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))
        return [{"generated_text": "local answer"}]


def test_huggingface_hub_client_uses_inference_chat_completion() -> None:
    FakeInferenceClient.instances = []
    client = HuggingFaceClient(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        provider="hf-inference",
        token="test-token",
        timeout_s=12.0,
        client_cls=FakeInferenceClient,
    )

    result = client.chat_with_meta(
        [{"role": "user", "content": "hello"}],
        max_tokens=9,
        temperature=0.1,
        top_p=0.8,
    )

    assert result.text == "hf answer"
    assert result.model == "Qwen/Qwen2.5-7B-Instruct"
    assert result.usage is not None
    assert result.usage.input_tokens == 4
    assert result.metadata["provider"] == "huggingface"
    assert FakeInferenceClient.instances[0].kwargs == {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "provider": "hf-inference",
        "token": "test-token",
        "timeout": 12.0,
    }
    assert FakeInferenceClient.instances[0].calls[0]["max_tokens"] == 9
    assert FakeInferenceClient.instances[0].calls[0]["temperature"] == 0.1


def test_huggingface_endpoint_base_url_is_not_constructed_with_model() -> None:
    FakeInferenceClient.instances = []
    client = HuggingFaceClient(
        model_name="endpoint-model",
        base_url="https://example.endpoint/v1",
        token="test-token",
        client_cls=FakeInferenceClient,
    )

    result = client.chat_with_meta([{"role": "user", "content": "hello"}])

    assert result.text == "hf answer"
    assert FakeInferenceClient.instances[0].kwargs == {
        "base_url": "https://example.endpoint/v1",
        "token": "test-token",
    }
    assert FakeInferenceClient.instances[0].calls[0]["model"] == "endpoint-model"


def test_huggingface_local_client_uses_transformers_pipeline() -> None:
    fake_pipe = FakePipeline()

    def pipeline_factory(**kwargs):
        assert kwargs["task"] == "text-generation"
        assert kwargs["model"] == "local/model"
        return fake_pipe

    client = HuggingFaceClient(
        model_name="local/model",
        backend="local",
        pipeline_factory=pipeline_factory,
    )

    result = client.chat_with_meta(
        [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hello"}],
        max_tokens=5,
        temperature=0.0,
    )

    assert result.text == "local answer"
    assert result.usage is not None
    assert result.usage.output_tokens == 2
    assert result.metadata["backend"] == "local"
    assert fake_pipe.calls[0][1]["max_new_tokens"] == 5
    assert fake_pipe.calls[0][1]["do_sample"] is False


def test_model_provider_prefix_selects_huggingface() -> None:
    provider, model = split_model_provider_prefix("hf:mistralai/Mistral-7B-Instruct-v0.3")

    assert provider == "huggingface"
    assert model == "mistralai/Mistral-7B-Instruct-v0.3"
    client = build_llm_client(
        model_name="hf:mistralai/Mistral-7B-Instruct-v0.3",
        client_cls=FakeInferenceClient,
    )
    assert isinstance(client, HuggingFaceClient)
    assert client.model_name == "mistralai/Mistral-7B-Instruct-v0.3"


def test_zero_shot_strategy_does_not_build_retrieval_for_huggingface() -> None:
    args = SimpleNamespace(
        model="hf:Qwen/Qwen2.5-7B-Instruct",
        model_provider=None,
        hf_backend="hub",
        hf_provider=None,
        hf_token=None,
        hf_base_url=None,
        hf_timeout_s=None,
        hf_device=None,
        hf_device_map=None,
        hf_dtype=None,
        hf_trust_remote_code=False,
        openai_api_key=None,
        openai_base_url=None,
        openai_timeout_s=None,
        debate_use_tools=False,
        debate_rounds=2,
        debate_agent_max_tokens=256,
        debate_judge_max_tokens=16,
        tool_call_budget=None,
    )

    base = build_base_client(args)
    strategies = build_strategy_clients(args, "mmlu_redux", strategy_names=["zero_shot"])

    assert isinstance(base, HuggingFaceClient)
    assert list(strategies) == ["zero_shot"]
    assert isinstance(strategies["zero_shot"], HuggingFaceClient)


def test_self_consistency_strategy_wraps_huggingface_without_retrieval() -> None:
    args = SimpleNamespace(
        model="hf:Qwen/Qwen2.5-7B-Instruct",
        model_provider=None,
        hf_backend="hub",
        hf_provider=None,
        hf_token=None,
        hf_base_url=None,
        hf_timeout_s=None,
        hf_device=None,
        hf_device_map=None,
        hf_dtype=None,
        hf_trust_remote_code=False,
        openai_api_key=None,
        openai_base_url=None,
        openai_timeout_s=None,
        debate_use_tools=False,
        debate_rounds=2,
        debate_agent_max_tokens=256,
        debate_judge_max_tokens=16,
        tool_call_budget=None,
        self_consistency_samples=7,
        self_consistency_temperature=0.9,
        self_consistency_top_p=0.8,
    )

    strategies = build_strategy_clients(args, "mmlu_redux", strategy_names=["self_consistency"])

    assert list(strategies) == ["self_consistency"]
    assert isinstance(strategies["self_consistency"], SelfConsistencyClient)
    assert isinstance(strategies["self_consistency"].inner, HuggingFaceClient)
    assert strategies["self_consistency"].samples == 7
