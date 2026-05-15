from __future__ import annotations

from types import SimpleNamespace

from scripts.eval_protocols import CANONICAL_RUNTIME_NAMES
from src.eval.runtime import build_strategy_clients, canonicalize_strategy_name, parse_strategy_names
from src.models.base_client import BaseLLMClient
from src.models.least_to_most import LeastToMostClient
from src.models.self_consistency import SelfConsistencyClient
from src.orchestration.agent_client import AgentClient, DebateClient, FallbackClient
from src.orchestration.openai_tool_client import OpenAIToolClient
from src.orchestration.react_client import ReActClient


class DummyClient(BaseLLMClient):
    model_name = "dummy"

    def chat(self, messages: list[dict[str, object]], **kwargs) -> str:
        return "A"


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        model=None,
        model_provider=None,
        hf_backend=None,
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
        no_tools=False,
        tool_retrieval_source="none",
        debate_use_tools=False,
        debate_rounds=1,
        debate_agent_max_tokens=64,
        debate_judge_max_tokens=8,
        tool_call_budget=1,
        self_consistency_samples=3,
        self_consistency_temperature=0.8,
        self_consistency_top_p=None,
        least_to_most_max_subproblems=3,
        least_to_most_decomposition_max_tokens=128,
        least_to_most_subproblem_max_tokens=96,
        least_to_most_final_max_tokens=16,
        react_steps=2,
        react_step_max_tokens=128,
        react_observation_chars=500,
        react_code_timeout_s=2.0,
        tool_calling_steps=2,
        tool_calling_observation_chars=500,
        tool_calling_code_timeout_s=2.0,
        disable_parallel_tool_calls=False,
    )


def test_runtime_registry_aliases_and_default_order() -> None:
    assert canonicalize_strategy_name("baseline") == "zero_shot"
    assert canonicalize_strategy_name("self-consistency") == "self_consistency"
    assert parse_strategy_names(None) == list(CANONICAL_RUNTIME_NAMES)


def test_openai_runtimes_expose_native_tools_by_default(monkeypatch) -> None:
    import src.eval.runtime as runtime_module

    monkeypatch.setattr(runtime_module, "build_base_client", lambda args: DummyClient())
    monkeypatch.setattr(runtime_module, "build_retrieval_tool", lambda args, openai_factory=None: object())

    strategies = build_strategy_clients(
        _args(),
        "mmlu_redux",
        strategy_names=[
            "zero_shot",
            "self_consistency",
            "least_to_most",
            "react",
            "tool_calling",
            "retrieval",
            "retrieval_verify",
            "reasoning_fallback",
            "debate",
        ],
    )

    assert isinstance(strategies["zero_shot"], OpenAIToolClient)
    assert isinstance(strategies["self_consistency"], SelfConsistencyClient)
    assert isinstance(strategies["self_consistency"].inner, OpenAIToolClient)
    assert isinstance(strategies["least_to_most"], LeastToMostClient)
    assert isinstance(strategies["least_to_most"].inner, OpenAIToolClient)
    assert isinstance(strategies["react"], ReActClient)
    assert isinstance(strategies["tool_calling"], OpenAIToolClient)
    assert strategies["tool_calling"].retrieval_tool is None
    assert isinstance(strategies["retrieval"], AgentClient)
    assert isinstance(strategies["retrieval_verify"], AgentClient)
    assert isinstance(strategies["reasoning_fallback"], FallbackClient)
    assert isinstance(strategies["debate"], DebateClient)
    assert isinstance(strategies["debate"].agent_a, OpenAIToolClient)
    assert isinstance(strategies["debate"].judge, OpenAIToolClient)
    assert strategies["debate"].agent_a.retrieval_tool is None


def test_no_tools_disables_native_wrapping(monkeypatch) -> None:
    import src.eval.runtime as runtime_module

    args = _args()
    args.no_tools = True
    monkeypatch.setattr(runtime_module, "build_base_client", lambda args: DummyClient())
    monkeypatch.setattr(runtime_module, "build_retrieval_tool", lambda args, openai_factory=None: object())

    strategies = build_strategy_clients(
        args,
        "mmlu_redux",
        strategy_names=["zero_shot", "self_consistency", "least_to_most", "tool_calling", "debate"],
    )

    assert type(strategies["zero_shot"]) is DummyClient
    assert isinstance(strategies["self_consistency"], SelfConsistencyClient)
    assert type(strategies["self_consistency"].inner) is DummyClient
    assert isinstance(strategies["least_to_most"], LeastToMostClient)
    assert type(strategies["least_to_most"].inner) is DummyClient
    assert type(strategies["tool_calling"]) is DummyClient
    assert isinstance(strategies["debate"], DebateClient)
    assert type(strategies["debate"].agent_a) is DummyClient
    assert type(strategies["debate"].judge) is DummyClient


def test_native_tool_retrieval_source_is_explicit(monkeypatch) -> None:
    import src.eval.runtime as runtime_module

    args = _args()
    args.tool_retrieval_source = "arxiv"
    calls = []

    def fake_retrieval_tool(args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(runtime_module, "build_base_client", lambda args: DummyClient())
    monkeypatch.setattr(runtime_module, "build_retrieval_tool", fake_retrieval_tool)

    strategies = build_strategy_clients(args, "mmlu_redux", strategy_names=["zero_shot"])

    assert isinstance(strategies["zero_shot"], OpenAIToolClient)
    assert strategies["zero_shot"].retrieval_tool is not None
    assert calls == [
        {
            "openai_factory": None,
            "primary_source_name": "arxiv",
            "include_scholar": False,
            "include_arxiv": False,
        }
    ]
