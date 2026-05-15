from __future__ import annotations

from typing import Callable

from src.eval.config import EvalConfig
from scripts.eval_protocols import (
    CANONICAL_RUNTIME_NAMES,
    RuntimeContext,
    build_runtime_clients,
    canonicalize_runtime_name,
    parse_runtime_names,
)
from scripts.eval_protocols.common import build_agent_client, build_native_tool_client
from src.models.base_client import BaseLLMClient
from src.models.client_factory import build_llm_client, normalize_model_provider
from src.models.openai_factory import ThreadLocalOpenAIClientFactory
from src.orchestration import (
    CalculatorTool,
    CodeExecutionTool,
    ReasoningTool,
    RetrievalTool,
    VerificationTool,
)
from src.retrieval.arxiv_source import ArxivSource
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.wikipedia_source import WikipediaSource


CANONICAL_STRATEGIES = CANONICAL_RUNTIME_NAMES


def canonicalize_strategy_name(name: str) -> str:
    return canonicalize_runtime_name(name)


def parse_strategy_names(value: str | None) -> list[str]:
    return parse_runtime_names(value)


def parse_filter_error_types(value: str | None) -> set[str] | None:
    if not value:
        return None
    items = {item.strip() for item in value.split(",") if item.strip()}
    return items or None


def build_eval_config(args: object) -> EvalConfig:
    return EvalConfig(
        split=getattr(args, "split"),
        temperature=float(getattr(args, "temperature")),
        top_p=float(getattr(args, "top_p")),
        max_tokens=int(getattr(args, "max_tokens")),
        max_workers=max(1, int(getattr(args, "max_workers", 1))),
        max_retries=max(1, int(getattr(args, "max_retries", 6))),
        retry_base_seconds=max(0.0, float(getattr(args, "retry_base_seconds", 1.0))),
    )


def build_base_client(args: object) -> BaseLLMClient:
    return build_llm_client(
        model_name=getattr(args, "model", None),
        provider=getattr(args, "model_provider", None),
        openai_api_key=getattr(args, "openai_api_key", None),
        openai_base_url=getattr(args, "openai_base_url", None),
        openai_timeout_s=getattr(args, "openai_timeout_s", None),
        reasoning_effort=getattr(args, "reasoning_effort", None),
        nim_api_key=getattr(args, "nim_api_key", None),
        nim_base_url=getattr(args, "nim_base_url", None),
        nim_timeout_s=getattr(args, "nim_timeout_s", None),
        nim_thinking=bool(getattr(args, "nim_thinking", False)),
        nim_stream=bool(getattr(args, "nim_stream", False)),
        hf_backend=getattr(args, "hf_backend", None),
        hf_provider=getattr(args, "hf_provider", None),
        hf_token=getattr(args, "hf_token", None),
        hf_base_url=getattr(args, "hf_base_url", None),
        hf_timeout_s=getattr(args, "hf_timeout_s", None),
        hf_device=getattr(args, "hf_device", None),
        hf_device_map=getattr(args, "hf_device_map", None),
        hf_dtype=getattr(args, "hf_dtype", None),
        hf_trust_remote_code=bool(getattr(args, "hf_trust_remote_code", False)),
    )


def native_tools_enabled(args: object) -> bool:
    if bool(getattr(args, "no_tools", False)):
        return False
    provider = normalize_model_provider(getattr(args, "model_provider", None), getattr(args, "model", None))
    return provider == "openai"


def native_tool_retrieval_source(args: object) -> str:
    source = str(getattr(args, "tool_retrieval_source", "none") or "none").strip().lower()
    if source in {"off", "false", "no"}:
        return "none"
    if source not in {"none", "arxiv", "wikipedia"}:
        raise ValueError("tool_retrieval_source must be one of: none, arxiv, wikipedia")
    return source


def build_retrieval_tool(
    args: object,
    *,
    openai_factory: ThreadLocalOpenAIClientFactory | None = None,
    primary_source_name: str | None = None,
    include_scholar: bool | None = None,
    include_arxiv: bool | None = None,
) -> RetrievalTool:
    source_name = primary_source_name or getattr(args, "primary_source", "wikipedia")
    primary_source = ArxivSource() if source_name == "arxiv" else WikipediaSource(language="en")
    return RetrievalTool(
        source=primary_source,
        retriever=HybridRetriever(openai_factory=openai_factory),
        top_k=int(getattr(args, "top_k", 6)),
        pages=int(getattr(args, "pages", 5)),
        use_mmr=(not bool(getattr(args, "no_mmr", False))),
        include_scholar=bool(getattr(args, "use_scholar", False)) if include_scholar is None else bool(include_scholar),
        scholar_results=int(getattr(args, "scholar_results", 5)),
        include_arxiv=bool(getattr(args, "use_arxiv", False)) if include_arxiv is None else bool(include_arxiv),
        arxiv_results=int(getattr(args, "arxiv_results", 5)),
        arxiv_sort_by=str(getattr(args, "arxiv_sort_by", "relevance")),
        arxiv_sort_order=str(getattr(args, "arxiv_sort_order", "descending")),
        use_local_kb=bool(getattr(args, "use_local_kb", False)),
        local_kb_max_docs=int(getattr(args, "local_kb_max_docs", 12)),
        use_cache=(not bool(getattr(args, "no_cache", False))),
    )


def build_strategy_clients(
    args: object,
    task_name: str,
    strategy_names: list[str] | None = None,
) -> dict[str, BaseLLMClient]:
    base_client = build_base_client(args)
    validator = _build_validator(task_name)
    max_tool_calls = getattr(args, "tool_call_budget", None)
    max_tool_calls = int(max_tool_calls) if max_tool_calls is not None else None
    retrieval_tool: RetrievalTool | None = None
    native_retrieval_tool: RetrievalTool | None = None
    tools_enabled = native_tools_enabled(args)
    native_retrieval_source = native_tool_retrieval_source(args)

    def get_retrieval_tool() -> RetrievalTool:
        nonlocal retrieval_tool
        if retrieval_tool is None:
            retrieval_tool = build_retrieval_tool(
                args,
                openai_factory=getattr(base_client, "openai_factory", None),
            )
        return retrieval_tool

    def get_native_retrieval_tool() -> RetrievalTool | None:
        nonlocal native_retrieval_tool
        if native_retrieval_source == "none":
            return None
        if native_retrieval_tool is None:
            native_retrieval_tool = build_retrieval_tool(
                args,
                openai_factory=getattr(base_client, "openai_factory", None),
                primary_source_name=native_retrieval_source,
                include_scholar=False,
                include_arxiv=False,
            )
        return native_retrieval_tool

    def wrap_with_native_tools(client: BaseLLMClient) -> BaseLLMClient:
        if not tools_enabled:
            return client
        return build_native_tool_client(
            base_client=client,
            retrieval_tool=get_native_retrieval_tool(),
            args=args,
            max_tool_calls=max_tool_calls,
            answer_validator=validator,
        )

    runtime_context = RuntimeContext(
        args=args,
        task_name=task_name,
        base_client=base_client,
        validator=validator,
        max_tool_calls=max_tool_calls,
        get_retrieval_tool=get_retrieval_tool,
        tools_enabled=tools_enabled,
        wrap_with_native_tools=wrap_with_native_tools,
    )
    return build_runtime_clients(runtime_context, strategy_names)


def build_client_from_flags(args: object, base_client: BaseLLMClient | None = None) -> BaseLLMClient:
    client = base_client or build_base_client(args)
    if not (
        bool(getattr(args, "agent", False))
        or bool(getattr(args, "enable_retrieval", False))
        or bool(getattr(args, "enable_reasoning", False))
        or bool(getattr(args, "enable_verify", False))
        or bool(getattr(args, "enable_calc", False))
        or bool(getattr(args, "enable_code", False))
    ):
        if native_tools_enabled(args):
            max_tool_calls = getattr(args, "tool_call_budget", None)
            max_tool_calls = int(max_tool_calls) if max_tool_calls is not None else None
            retrieval_source = native_tool_retrieval_source(args)
            retrieval_tool = None
            if retrieval_source != "none":
                retrieval_tool = build_retrieval_tool(
                    args,
                    openai_factory=getattr(client, "openai_factory", None),
                    primary_source_name=retrieval_source,
                    include_scholar=False,
                    include_arxiv=False,
                )
            return build_native_tool_client(
                base_client=client,
                retrieval_tool=retrieval_tool,
                args=args,
                max_tool_calls=max_tool_calls,
                answer_validator=_build_validator(getattr(args, "task", "")),
            )
        return client

    retrieval_tool = build_retrieval_tool(
        args,
        openai_factory=getattr(client, "openai_factory", None),
    )
    tools: list[object] = []
    if bool(getattr(args, "enable_retrieval", False)) or bool(getattr(args, "agent", False)):
        tools.append(retrieval_tool)
    if bool(getattr(args, "enable_reasoning", False)):
        tools.append(ReasoningTool(client=client))
    if bool(getattr(args, "enable_calc", False)):
        tools.append(CalculatorTool())
    if bool(getattr(args, "enable_code", False)):
        tools.append(CodeExecutionTool())
    if bool(getattr(args, "enable_verify", False)):
        tools.append(VerificationTool(client=client))

    max_tool_calls = getattr(args, "tool_call_budget", None)
    max_tool_calls = int(max_tool_calls) if max_tool_calls is not None else None
    return build_agent_client(client, tools, max_tool_calls)


def _build_validator(task_name: str) -> Callable[[str], bool] | None:
    if task_name == "mmlu_redux":
        from src.utils.choices import parse_default_choice_label

        return lambda text: parse_default_choice_label(text) is not None
    return None
