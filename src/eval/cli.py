from __future__ import annotations

import argparse
from typing import Literal

from src.models.client_factory import add_model_client_args


def add_task_io_args(parser: argparse.ArgumentParser, *, output_arg: Literal["out_dir", "out_root"]) -> None:
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument(f"--{output_arg}", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--dataset_format", type=str, default=None)


def add_eval_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--model", type=str, default=None)
    add_model_client_args(parser)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--max_workers", "--workers", dest="max_workers", type=int, default=1)
    parser.add_argument("--max_retries", type=int, default=6)
    parser.add_argument("--retry_base_seconds", type=float, default=1.0)
    parser.add_argument(
        "--no_tools",
        "--disable_tools",
        dest="no_tools",
        action="store_true",
        help="Disable default OpenAI-native tool exposure for runtime strategies.",
    )
    parser.add_argument(
        "--tool_retrieval_source",
        "--native_tool_retrieval_source",
        dest="tool_retrieval_source",
        type=str,
        default="none",
        choices=["none", "arxiv", "wikipedia"],
        help="Optional retrieval source exposed inside OpenAI-native tools. Default keeps retrieval off.",
    )
    parser.add_argument("--self_consistency_samples", type=int, default=5)
    parser.add_argument("--self_consistency_temperature", type=float, default=0.7)
    parser.add_argument("--self_consistency_top_p", type=float, default=None)
    parser.add_argument("--least_to_most_max_subproblems", type=int, default=5)
    parser.add_argument("--least_to_most_decomposition_max_tokens", type=int, default=512)
    parser.add_argument("--least_to_most_subproblem_max_tokens", type=int, default=256)
    parser.add_argument("--least_to_most_final_max_tokens", type=int, default=64)


def add_eval_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max_per_subject", type=int, default=None)
    parser.add_argument("--filter_error_types", type=str, default=None)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--detailed_summary", action="store_true")


def add_debate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--debate_rounds", type=int, default=2)
    parser.add_argument("--debate_agent_max_tokens", type=int, default=256)
    parser.add_argument("--debate_judge_max_tokens", type=int, default=16)
    parser.add_argument("--debate_use_tools", action="store_true")


def add_react_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--react_steps", type=int, default=4)
    parser.add_argument("--react_step_max_tokens", type=int, default=512)
    parser.add_argument("--react_observation_chars", type=int, default=1800)
    parser.add_argument("--react_code_timeout_s", type=float, default=6.0)
    parser.add_argument("--tool_calling_steps", type=int, default=4)
    parser.add_argument("--tool_calling_observation_chars", type=int, default=1800)
    parser.add_argument("--tool_calling_code_timeout_s", type=float, default=6.0)
    parser.add_argument("--disable_parallel_tool_calls", action="store_true")


def add_retrieval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument("--pages", type=int, default=5)
    parser.add_argument("--primary_source", type=str, default="wikipedia", choices=["wikipedia", "arxiv"])
    parser.add_argument("--no_mmr", action="store_true")
    parser.add_argument("--use_scholar", action="store_true")
    parser.add_argument("--scholar_results", type=int, default=5)
    parser.add_argument("--use_arxiv", action="store_true")
    parser.add_argument("--arxiv_results", type=int, default=5)
    parser.add_argument("--arxiv_sort_by", type=str, default="relevance")
    parser.add_argument("--arxiv_sort_order", type=str, default="descending")
    parser.add_argument("--use_local_kb", action="store_true")
    parser.add_argument("--local_kb_max_docs", type=int, default=12)
    parser.add_argument("--tool_call_budget", type=int, default=None)
    parser.add_argument("--no_cache", action="store_true")
