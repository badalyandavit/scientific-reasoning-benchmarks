from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.io import write_jsonl

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None


def _parse_csv(value: str | None) -> set[str] | None:
    if value is None:
        return None
    items = {x.strip() for x in value.split(",") if x.strip()}
    return items or None


def _iter_configs(dataset_id: str, configs_arg: str, cache_dir: str | None) -> list[str | None]:
    if configs_arg.strip().lower() != "all":
        return [x.strip() for x in configs_arg.split(",") if x.strip()]

    try:
        from src.benchmarks.mmlu_redux import _list_subjects
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'datasets'. Install with: pip install datasets") from exc

    configs = _list_subjects(dataset_id, cache_dir=cache_dir)
    if not configs:
        raise RuntimeError(f"No configs found for dataset '{dataset_id}'.")
    return configs


def _should_keep(error_type: str | None, include: set[str] | None, exclude: set[str] | None) -> bool:
    tag = (error_type or "").strip()
    if include is not None and tag not in include:
        return False
    if exclude is not None and tag in exclude:
        return False
    return True


def _to_jsonl_row(config: str, idx: int, sample: dict[str, object], *, split: str) -> dict[str, object] | None:
    question = str(sample.get("question", "")).strip()
    choices = sample.get("choices", [])
    answer = sample.get("answer")
    if not question:
        return None
    if not isinstance(choices, list) or not choices:
        return None
    if not isinstance(answer, int):
        return None
    if answer < 0 or answer >= len(choices):
        return None

    metadata: dict[str, object] = {
        "error_type": sample.get("error_type"),
        "source_index": idx,
        "source_subject": config,
        "source_task": "mmlu_redux",
        "split": split,
    }
    for key in ("source", "correct_answer", "potential_reason"):
        value = sample.get(key)
        if value is not None:
            metadata[key] = value

    return {
        "id": f"mmlu_redux_{split}_{config}_{idx}",
        "question": question,
        "choices": [str(x) for x in choices],
        "answer": answer,
        "subject": config,
        "metadata": metadata,
    }


def _load_rows(
    *,
    dataset_id: str,
    config: str | None,
    split: str,
    cache_dir: str | None,
    include_error_types: set[str] | None,
    exclude_error_types: set[str] | None,
    limit_per_config: int | None,
) -> list[dict[str, object]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'datasets'. Install with: pip install datasets") from exc

    subject_name = config if config is not None else "default"
    if config is None:
        ds = load_dataset(dataset_id, split=split, cache_dir=cache_dir)
    else:
        ds = load_dataset(dataset_id, name=config, split=split, cache_dir=cache_dir)

    rows: list[dict[str, object]] = []
    for idx, sample in enumerate(ds):
        error_type = str(sample.get("error_type", "")).strip()
        if not _should_keep(error_type, include_error_types, exclude_error_types):
            continue
        row = _to_jsonl_row(subject_name, idx, sample, split=split)
        if row is None:
            continue
        rows.append(row)
        if limit_per_config is not None and len(rows) >= limit_per_config:
            break
    return rows


def _progress_configs(configs: list[str | None]):
    if tqdm is None:
        return configs
    return tqdm(configs, desc="mmlu_redux_configs", unit="cfg", dynamic_ncols=True, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MMLU-Redux and save as JSONL for this repo.")
    parser.add_argument("--dataset-id", default="edinburgh-dawg/mmlu-redux-2.0")
    parser.add_argument("--configs", default="all", help="Comma-separated config names, or 'all'.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default="data/mmlu_redux.jsonl")
    parser.add_argument("--include-error-types", default=None, help="Comma-separated values from error_type to keep.")
    parser.add_argument("--exclude-error-types", default=None, help="Comma-separated values from error_type to drop.")
    parser.add_argument("--limit-per-config", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    include_error_types = _parse_csv(args.include_error_types)
    exclude_error_types = _parse_csv(args.exclude_error_types)
    configs = _iter_configs(args.dataset_id, args.configs, args.cache_dir)

    all_rows: list[dict[str, object]] = []
    for config in _progress_configs(configs):
        config_label = config if config is not None else "default"
        print(f"Loading config={config_label} split={args.split} ...", file=sys.stderr, flush=True)
        rows = _load_rows(
            dataset_id=args.dataset_id,
            config=config,
            split=args.split,
            cache_dir=args.cache_dir,
            include_error_types=include_error_types,
            exclude_error_types=exclude_error_types,
            limit_per_config=args.limit_per_config,
        )
        all_rows.extend(rows)
        print(f"  kept {len(rows)} rows", file=sys.stderr, flush=True)

    if args.max_rows is not None:
        all_rows = all_rows[: args.max_rows]

    output_path = Path(args.output)
    written = write_jsonl(output_path, all_rows, overwrite=args.overwrite)
    print(f"Wrote {written} rows to {output_path}")


if __name__ == "__main__":
    main()
