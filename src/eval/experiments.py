from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    build_eval_config,
    build_strategy_clients,
    canonicalize_strategy_name,
    parse_filter_error_types,
    parse_strategy_names,
)
from src.utils.io import ensure_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_task_io_args(parser, output_arg="out_root")
    add_eval_generation_args(parser)
    add_eval_selection_args(parser)
    parser.add_argument("--strategies", type=str, default=None)
    add_debate_args(parser)
    add_react_args(parser)
    add_retrieval_args(parser)
    parser.add_argument("--ablation_config", type=str, default=None)
    return parser.parse_args()


def _expand_grid(grid: dict[str, list]) -> list[dict[str, object]]:
    combos: list[dict[str, object]] = [{}]
    for key, values in grid.items():
        next_combos: list[dict[str, object]] = []
        for value in values:
            for base in combos:
                out = dict(base)
                out[key] = value
                next_combos.append(out)
        combos = next_combos
    return combos


def _format_run_name(overrides: dict[str, object]) -> str:
    if "name" in overrides and isinstance(overrides["name"], str):
        return overrides["name"]
    parts = []
    for key in sorted(overrides.keys()):
        if key in {"name", "strategies", "strategy"}:
            continue
        value = overrides[key]
        parts.append(f"{key}={str(value).replace('/', '_')}")
    return "run_" + ("_".join(parts) if parts else "default")


def _strategy_selection_to_cli(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return ",".join(canonicalize_strategy_name(item) for item in value.split(",") if item.strip())
    if isinstance(value, list):
        return ",".join(canonicalize_strategy_name(str(item)) for item in value if str(item).strip())
    raise ValueError(f"strategies must be a string or list, got {type(value).__name__}")


def _run_strategies(overrides: dict[str, object], configured_strategies: object) -> str | None:
    if "strategies" in overrides:
        return _strategy_selection_to_cli(overrides["strategies"])
    if "strategy" in overrides:
        return _strategy_selection_to_cli(overrides["strategy"])
    return _strategy_selection_to_cli(configured_strategies)


def _run_once(args: argparse.Namespace, out_root: str) -> None:
    ensure_dir(out_root)

    cfg = build_eval_config(args)
    task = get_task(args.task, dataset_path=args.dataset_path, dataset_format=args.dataset_format)
    filter_error_types = parse_filter_error_types(args.filter_error_types)
    selected = parse_strategy_names(args.strategies)
    strategies = build_strategy_clients(args, task.name, strategy_names=selected)

    for name in selected:
        if name not in strategies:
            raise ValueError(f"Unknown strategy in selection: {name}")
        out_dir = f"{out_root}/{name}"
        run_eval(
            task=task,
            client=strategies[name],
            out_dir=out_dir,
            cfg=cfg,
            max_per_subject=args.max_per_subject,
            filter_error_types=filter_error_types,
            resume=(not args.no_resume),
            runtime_name=name,
            detailed_summary=bool(args.detailed_summary),
        )


def main() -> None:
    args = _parse_args()
    if args.ablation_config:
        cfg_path = Path(args.ablation_config)
        if not cfg_path.exists():
            raise FileNotFoundError(f"ablation config not found: {cfg_path}")
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        grid = config.get("grid", {}) if isinstance(config, dict) else {}
        runs: list[dict[str, object]] = []
        if isinstance(grid, dict) and grid:
            runs.extend(_expand_grid(grid))
        extra_runs = config.get("runs", []) if isinstance(config, dict) else []
        if isinstance(extra_runs, list):
            runs.extend([run for run in extra_runs if isinstance(run, dict)])
        if not runs:
            runs = [{}]

        configured_strategies = config.get("strategies") if isinstance(config, dict) else None
        for overrides in runs:
            run_name = _format_run_name(overrides)
            merged = dict(vars(args))
            merged.update({key: value for key, value in overrides.items() if key not in {"name", "strategy", "strategies"}})
            local_args = argparse.Namespace(**merged)
            selected_strategies = _run_strategies(overrides, configured_strategies)
            if selected_strategies is not None:
                local_args.strategies = selected_strategies
            out_root = f"{args.out_root}/{run_name}"
            _run_once(local_args, out_root)
        return

    _run_once(args, args.out_root)


if __name__ == "__main__":
    main()
