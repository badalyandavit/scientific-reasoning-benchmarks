from __future__ import annotations

import argparse

from src.models.client_factory import add_model_client_args, build_llm_client
from src.orchestration.orchestrator import ToolOrchestrator
from src.orchestration.builtin_tools import CalculatorTool, CodeExecutionTool, ReasoningTool, VerificationTool
from src.orchestration.retrieval_tool import RetrievalTool
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.arxiv_source import ArxivSource
from src.retrieval.wikipedia_source import WikipediaSource


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--question", type=str, required=True)
    p.add_argument("--model", type=str, default=None)
    add_model_client_args(p)
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--pages", type=int, default=5)
    p.add_argument("--primary_source", type=str, default="wikipedia", choices=["wikipedia", "arxiv"])
    p.add_argument("--no_mmr", action="store_true")
    p.add_argument("--use_scholar", action="store_true")
    p.add_argument("--scholar_results", type=int, default=5)
    p.add_argument("--use_arxiv", action="store_true")
    p.add_argument("--arxiv_results", type=int, default=5)
    p.add_argument("--arxiv_sort_by", type=str, default="relevance")
    p.add_argument("--arxiv_sort_order", type=str, default="descending")
    p.add_argument("--use_local_kb", action="store_true")
    p.add_argument("--local_kb_max_docs", type=int, default=12)
    p.add_argument("--enable_calc", action="store_true")
    p.add_argument("--enable_code", action="store_true")
    p.add_argument("--enable_reasoning", action="store_true")
    p.add_argument("--enable_verify", action="store_true")
    p.add_argument("--show_context", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    client = build_llm_client(
        model_name=args.model,
        provider=args.model_provider,
        openai_api_key=args.openai_api_key,
        openai_base_url=args.openai_base_url,
        openai_timeout_s=args.openai_timeout_s,
        hf_backend=args.hf_backend,
        hf_provider=args.hf_provider,
        hf_token=args.hf_token,
        hf_base_url=args.hf_base_url,
        hf_timeout_s=args.hf_timeout_s,
        hf_device=args.hf_device,
        hf_device_map=args.hf_device_map,
        hf_dtype=args.hf_dtype,
        hf_trust_remote_code=args.hf_trust_remote_code,
    )

    primary_source = ArxivSource() if args.primary_source == "arxiv" else WikipediaSource(language="en")
    tools = [
        RetrievalTool(
            source=primary_source,
            retriever=HybridRetriever(openai_factory=getattr(client, "openai_factory", None)),
            top_k=args.top_k,
            pages=args.pages,
            use_mmr=(not args.no_mmr),
            include_scholar=args.use_scholar,
            scholar_results=args.scholar_results,
            include_arxiv=args.use_arxiv,
            arxiv_results=args.arxiv_results,
            arxiv_sort_by=args.arxiv_sort_by,
            arxiv_sort_order=args.arxiv_sort_order,
            use_local_kb=args.use_local_kb,
            local_kb_max_docs=args.local_kb_max_docs,
        )
    ]
    if args.enable_reasoning:
        tools.append(ReasoningTool(client=client))
    if args.enable_calc:
        tools.append(CalculatorTool())
    if args.enable_code:
        tools.append(CodeExecutionTool())
    if args.enable_verify:
        tools.append(VerificationTool(client=client))
    orchestrator = ToolOrchestrator(client=client, tools=tools)
    result = orchestrator.answer(args.question)

    if args.show_context:
        context = "\n\n".join(result.state.context_blocks).strip()
        if context:
            print("\n[retrieval_context]\n")
            print(context)

    print("\n[answer]\n")
    print(result.text)


if __name__ == "__main__":
    main()
