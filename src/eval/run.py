from __future__ import annotations

import argparse

from src.benchmarks.registry import get_task
from src.eval.cli import (
    add_debate_args,
    add_eval_generation_args,
    add_eval_selection_args,
    add_react_args,
    add_retrieval_args,
    add_task_io_args,
)
from src.eval.harness import run_eval
from src.eval.runtime import (
    build_base_client,
    build_client_from_flags,
    build_eval_config,
    build_strategy_clients,
    canonicalize_strategy_name,
    parse_filter_error_types,
)
from src.utils.io import ensure_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_task_io_args(parser, output_arg="out_dir")
    add_eval_generation_args(parser)
    add_eval_selection_args(parser)
    parser.add_argument("--strategy", type=str, default=None)
    parser.add_argument("--agent", action="store_true")
    parser.add_argument("--enable_retrieval", action="store_true")
    parser.add_argument("--enable_reasoning", action="store_true")
    parser.add_argument("--enable_verify", action="store_true")
    parser.add_argument("--enable_calc", action="store_true")
    parser.add_argument("--enable_code", action="store_true")
    add_debate_args(parser)
    add_react_args(parser)
    add_retrieval_args(parser)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    ensure_dir(args.out_dir)

    cfg = build_eval_config(args)
    task = get_task(args.task, dataset_path=args.dataset_path, dataset_format=args.dataset_format)
    filter_error_types = parse_filter_error_types(args.filter_error_types)

    if args.strategy:
        strategy_name = canonicalize_strategy_name(args.strategy)
        strategies = build_strategy_clients(args, task.name, strategy_names=[strategy_name])
        if strategy_name not in strategies:
            raise ValueError(f"Unknown strategy: {args.strategy}")
        client = strategies[strategy_name]
        runtime_name = strategy_name
    else:
        base_client = build_base_client(args)
        client = build_client_from_flags(args, base_client=base_client)
        runtime_name = "custom_agent" if (
            args.agent
            or args.enable_retrieval
            or args.enable_reasoning
            or args.enable_verify
            or args.enable_calc
            or args.enable_code
        ) else "zero_shot"

    run_eval(
        task=task,
        client=client,
        out_dir=args.out_dir,
        cfg=cfg,
        max_per_subject=args.max_per_subject,
        filter_error_types=filter_error_types,
        resume=(not args.no_resume),
        runtime_name=runtime_name,
        detailed_summary=bool(args.detailed_summary),
    )


if __name__ == "__main__":
    main()
