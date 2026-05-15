from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from src.benchmark_support.pricing import PriceBook


def _get(d: dict[str, Any], path: list[str], default: Any = None) -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return cur if cur is not None else default


def _find_summaries(root: Path) -> list[Path]:
    return sorted(root.rglob("summary.json"))


def _load_predictions(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _pass_at_k(rows: list[dict[str, Any]], k: int) -> float | None:
    if k <= 0:
        return None
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        eid = row.get("example_id")
        if isinstance(eid, str):
            grouped.setdefault(eid, []).append(row)
    vals = []
    for ex_rows in grouped.values():
        n = len(ex_rows)
        if n < k:
            continue
        c = sum(1 for r in ex_rows if r.get("correct", False))
        if c <= 0:
            vals.append(0.0)
            continue
        if n == k:
            vals.append(1.0)
            continue
        vals.append(1.0 - (math.comb(n - c, k) / math.comb(n, k)))
    if not vals:
        return None
    return sum(vals) / len(vals)


def _subset_accuracy(rows: list[dict[str, Any]], ids: set[str]) -> float | None:
    if not ids:
        return None
    correct = 0
    total = 0
    for row in rows:
        eid = row.get("example_id")
        if eid not in ids:
            continue
        total += 1
        if row.get("correct", False):
            correct += 1
    if total == 0:
        return None
    return correct / total


def _default_category_config() -> dict[str, list[str]]:
    return {
        "math_subjects": [
            "abstract_algebra",
            "college_mathematics",
            "high_school_mathematics",
            "elementary_mathematics",
            "high_school_statistics",
        ],
        "factual_subjects": [
            "high_school_world_history",
            "high_school_us_history",
            "high_school_european_history",
            "high_school_geography",
            "high_school_government_and_politics",
            "us_foreign_policy",
            "world_religions",
            "global_facts",
            "prehistory",
            "public_relations",
            "sociology",
        ],
        "multihop_triggers": [
            "based on the following",
            "based on the passage",
            "following statements",
            "which of the following is most likely",
            "which of the following best",
            "all of the following",
            "most likely to",
            "best explains",
            "according to the passage",
        ],
    }


def _load_category_config(path: Path | None) -> dict[str, list[str]]:
    if path is None or not path.exists():
        return _default_category_config()
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        return _default_category_config()
    cfg = _default_category_config()
    for key in ("math_subjects", "factual_subjects", "multihop_triggers"):
        if isinstance(obj.get(key), list):
            cfg[key] = [str(x) for x in obj[key]]
    return cfg


def _label_categories(row: dict[str, Any], cfg: dict[str, list[str]]) -> set[str]:
    out = set()
    subject = str(row.get("subject", "") or "").strip().lower()
    if subject in {s.lower() for s in cfg["math_subjects"]}:
        out.add("math")
    if subject in {s.lower() for s in cfg["factual_subjects"]}:
        out.add("factual_recall")
    q = str(row.get("question", "") or "").lower()
    for trig in cfg["multihop_triggers"]:
        if trig in q:
            out.add("multi_hop")
            break
    return out


def _category_accuracy(rows: list[dict[str, Any]], cfg: dict[str, list[str]]) -> dict[str, float | None]:
    totals = {"math": 0, "factual_recall": 0, "multi_hop": 0}
    correct = {"math": 0, "factual_recall": 0, "multi_hop": 0}
    for row in rows:
        cats = _label_categories(row, cfg)
        for c in cats:
            totals[c] += 1
            if row.get("correct", False):
                correct[c] += 1
    out: dict[str, float | None] = {}
    for c in totals:
        out[c] = (correct[c] / totals[c]) if totals[c] > 0 else None
    return out


def _pricing_path_from_default() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "pricing.json"


def _cost_for_rows(rows: list[dict[str, Any]], pricebook: PriceBook | None) -> tuple[float | None, str | None]:
    if pricebook is None:
        return None, None
    total_cost = 0.0
    saw_cost = False
    last_model = None
    multiple_models = False
    for row in rows:
        usage = row.get("usage")
        model = row.get("model")
        if not isinstance(usage, dict) or not isinstance(model, str) or not model.strip():
            continue
        pricing = pricebook.mapping.get(model.strip())
        if pricing is None:
            continue
        input_tokens = float(usage.get("input_tokens", 0) or 0)
        output_tokens = float(usage.get("output_tokens", 0) or 0)
        total_cost += (
            input_tokens / 1000.0 * pricing.input_price_per_1k_tokens
            + output_tokens / 1000.0 * pricing.output_price_per_1k_tokens
        )
        saw_cost = True
        if last_model is None:
            last_model = model.strip()
        elif last_model != model.strip():
            multiple_models = True
    if not saw_cost:
        return None, None
    return total_cost, ("multiple" if multiple_models else last_model)


def _cost_from_summary(summary: dict[str, Any], pricebook: PriceBook | None) -> tuple[float | None, str | None]:
    if pricebook is None:
        return None, None
    models = _get(summary, ["run_info", "models"], [])
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], str):
        return None, None
    pricing = pricebook.mapping.get(models[0])
    if pricing is None:
        return None, None
    total = float(_get(summary, ["global", "all", "total"], 0) or 0)
    avg_input = float(_get(summary, ["global", "all", "tokens", "avg_input_tokens"], 0) or 0)
    avg_output = float(_get(summary, ["global", "all", "tokens", "avg_output_tokens"], 0) or 0)
    if total <= 0:
        return None, models[0]
    total_cost = (
        (avg_input * total) / 1000.0 * pricing.input_price_per_1k_tokens
        + (avg_output * total) / 1000.0 * pricing.output_price_per_1k_tokens
    )
    return total_cost, models[0]


def _reference_predictions_path(summary_path: Path, strategy_name: str) -> Path | None:
    candidate = summary_path.parent.parent / strategy_name / "predictions.jsonl"
    if candidate.exists():
        return candidate
    if strategy_name == "zero_shot":
        legacy = summary_path.parent.parent / "baseline" / "predictions.jsonl"
        if legacy.exists():
            return legacy
    return None


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=None)
    p.add_argument("--summaries", type=str, default=None)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--with_predictions", action="store_true")
    p.add_argument("--baseline_strategy", type=str, default="zero_shot")
    p.add_argument("--category_config", type=str, default=None)
    p.add_argument("--pricing", type=str, default=str(_pricing_path_from_default()))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    summaries: list[Path] = []
    if args.summaries:
        for part in args.summaries.split(","):
            path = Path(part.strip())
            if path.exists():
                summaries.append(path)
    if args.root:
        summaries.extend(_find_summaries(Path(args.root)))
    summaries = sorted(set(summaries))
    if not summaries:
        raise FileNotFoundError("No summary.json files found.")

    pricing_path = Path(args.pricing)
    pricebook = PriceBook.from_json(pricing_path) if pricing_path.exists() else None
    category_cfg = _load_category_config(Path(args.category_config)) if args.category_config else _default_category_config()

    columns = [
        "run_dir",
        "strategy",
        "task",
        "split",
        "model",
        "max_workers",
        "total",
        "accuracy",
        "pass_at_1",
        "pass_at_2",
        "pass_at_5",
        "parse_rate",
        "invalid_rate",
        "latency_mean_s",
        "latency_p50_s",
        "latency_p95_s",
        "avg_input_tokens",
        "avg_output_tokens",
        "avg_total_tokens",
        "total_cost_usd",
        "cost_per_example_usd",
        "cost_per_correct_usd",
        "tool_calls_per_example",
        "tool_usage_rate",
        "tool_calls",
        "tool_calls_success",
        "tool_calls_error",
        "tool_calls_skipped",
        "tool_time_mean_s",
        "tool_time_p50_s",
        "tool_time_p95_s",
        "math_accuracy",
        "factual_accuracy",
        "multihop_accuracy",
        "acc_tool_used",
        "zero_shot_acc_tool_subset",
        "tool_benefit_vs_zero_shot",
        "accuracy_gain_vs_zero_shot",
        "extra_tool_calls_vs_zero_shot",
        "cost_delta_vs_zero_shot_usd",
        "accuracy_gain_per_extra_tool_call",
        "accuracy_gain_per_extra_usd",
    ]

    rows = []
    for path in summaries:
        obj = json.loads(path.read_text(encoding="utf-8"))
        run_dir = str(path.parent)
        strategy = path.parent.name

        global_all = _get(obj, ["global", "all"], {})
        tools = _get(global_all, ["tools"], {}) or {}
        tokens = _get(global_all, ["tokens"], {}) or {}
        latency = _get(global_all, ["latency_s"], {}) or {}
        tool_latency = _get(tools, ["tool_time_s"], {}) or {}
        models = _get(obj, ["run_info", "models"], []) or []
        model_value = models[0] if isinstance(models, list) and len(models) == 1 else ("multiple" if models else "")
        max_workers = _get(obj, ["run_info", "eval_cfg", "max_workers"], "")

        total_cost_usd, cost_model = _cost_from_summary(obj, pricebook)
        if cost_model and not model_value:
            model_value = cost_model

        row = {
            "run_dir": run_dir,
            "strategy": strategy,
            "task": _get(obj, ["run_info", "task"], ""),
            "split": _get(obj, ["run_info", "split"], ""),
            "model": model_value,
            "max_workers": max_workers,
            "total": _get(global_all, ["total"], 0),
            "accuracy": _get(global_all, ["accuracy"], 0.0),
            "pass_at_1": "",
            "pass_at_2": "",
            "pass_at_5": "",
            "parse_rate": _get(global_all, ["parse_rate"], 0.0),
            "invalid_rate": _get(global_all, ["invalid_rate"], 0.0),
            "latency_mean_s": _get(latency, ["mean"], 0.0),
            "latency_p50_s": _get(latency, ["p50"], 0.0),
            "latency_p95_s": _get(latency, ["p95"], 0.0),
            "avg_input_tokens": _get(tokens, ["avg_input_tokens"], ""),
            "avg_output_tokens": _get(tokens, ["avg_output_tokens"], ""),
            "avg_total_tokens": _get(tokens, ["avg_total_tokens"], ""),
            "total_cost_usd": total_cost_usd if total_cost_usd is not None else "",
            "cost_per_example_usd": "",
            "cost_per_correct_usd": "",
            "tool_calls_per_example": _get(tools, ["tool_calls_per_example"], ""),
            "tool_usage_rate": _get(tools, ["tool_usage_rate"], ""),
            "tool_calls": _get(tools, ["tool_calls"], ""),
            "tool_calls_success": _get(tools, ["tool_calls_success"], ""),
            "tool_calls_error": _get(tools, ["tool_calls_error"], ""),
            "tool_calls_skipped": _get(tools, ["tool_calls_skipped"], ""),
            "tool_time_mean_s": _get(tool_latency, ["mean"], ""),
            "tool_time_p50_s": _get(tool_latency, ["p50"], ""),
            "tool_time_p95_s": _get(tool_latency, ["p95"], ""),
            "math_accuracy": "",
            "factual_accuracy": "",
            "multihop_accuracy": "",
            "acc_tool_used": "",
            "zero_shot_acc_tool_subset": "",
            "tool_benefit_vs_zero_shot": "",
            "accuracy_gain_vs_zero_shot": "",
            "extra_tool_calls_vs_zero_shot": "",
            "cost_delta_vs_zero_shot_usd": "",
            "accuracy_gain_per_extra_tool_call": "",
            "accuracy_gain_per_extra_usd": "",
        }

        total = float(row["total"] or 0)
        accuracy = row["accuracy"] if isinstance(row["accuracy"], (int, float)) else None
        if total_cost_usd is not None and total > 0:
            row["cost_per_example_usd"] = total_cost_usd / total
        if total_cost_usd is not None and isinstance(accuracy, (int, float)) and accuracy > 0 and total > 0:
            row["cost_per_correct_usd"] = total_cost_usd / (accuracy * total)

        preds: list[dict[str, Any]] | None = None
        if args.with_predictions:
            preds_path = path.parent / "predictions.jsonl"
            if preds_path.exists():
                preds = _load_predictions(preds_path)
                p1 = _pass_at_k(preds, 1)
                p2 = _pass_at_k(preds, 2)
                p5 = _pass_at_k(preds, 5)
                row["pass_at_1"] = p1 if p1 is not None else ""
                row["pass_at_2"] = p2 if p2 is not None else ""
                row["pass_at_5"] = p5 if p5 is not None else ""

                cat_acc = _category_accuracy(preds, category_cfg)
                row["math_accuracy"] = cat_acc.get("math") if cat_acc.get("math") is not None else ""
                row["factual_accuracy"] = cat_acc.get("factual_recall") if cat_acc.get("factual_recall") is not None else ""
                row["multihop_accuracy"] = cat_acc.get("multi_hop") if cat_acc.get("multi_hop") is not None else ""

                tool_used_ids = {
                    r.get("example_id")
                    for r in preds
                    if isinstance(r.get("tool_metrics"), dict) and r["tool_metrics"].get("used_any")
                }
                tool_used_ids = {eid for eid in tool_used_ids if isinstance(eid, str)}
                acc_tool_used = _subset_accuracy(preds, tool_used_ids)
                row["acc_tool_used"] = acc_tool_used if acc_tool_used is not None else ""

                prediction_cost, prediction_model = _cost_for_rows(preds, pricebook)
                if prediction_cost is not None:
                    row["total_cost_usd"] = prediction_cost
                    if total > 0:
                        row["cost_per_example_usd"] = prediction_cost / total
                    if isinstance(accuracy, (int, float)) and accuracy > 0 and total > 0:
                        row["cost_per_correct_usd"] = prediction_cost / (accuracy * total)
                if prediction_model and not row["model"]:
                    row["model"] = prediction_model

                baseline_path = _reference_predictions_path(path, args.baseline_strategy)
                if baseline_path is not None:
                    base_preds = _load_predictions(baseline_path)
                    base_acc = _subset_accuracy(base_preds, tool_used_ids) if tool_used_ids else None
                    row["zero_shot_acc_tool_subset"] = base_acc if base_acc is not None else ""
                    if acc_tool_used is not None and base_acc is not None:
                        row["tool_benefit_vs_zero_shot"] = acc_tool_used - base_acc

                    base_cost, _ = _cost_for_rows(base_preds, pricebook)
                    base_accuracy = _subset_accuracy(base_preds, {str(r.get("example_id")) for r in base_preds if isinstance(r.get("example_id"), str)})
                    overall_base_acc = base_accuracy if base_accuracy is not None else None
                    if isinstance(accuracy, (int, float)) and overall_base_acc is not None:
                        row["accuracy_gain_vs_zero_shot"] = accuracy - overall_base_acc
                    base_tool_calls = sum(
                        int((r.get("tool_metrics") or {}).get("total_calls", 0) or 0)
                        for r in base_preds
                        if isinstance(r.get("tool_metrics"), dict)
                    )
                    current_tool_calls = sum(
                        int((r.get("tool_metrics") or {}).get("total_calls", 0) or 0)
                        for r in preds
                        if isinstance(r.get("tool_metrics"), dict)
                    )
                    extra_tool_calls = current_tool_calls - base_tool_calls
                    row["extra_tool_calls_vs_zero_shot"] = extra_tool_calls
                    if base_cost is not None and isinstance(row["total_cost_usd"], (int, float)):
                        row["cost_delta_vs_zero_shot_usd"] = row["total_cost_usd"] - base_cost
                    if (
                        isinstance(row["accuracy_gain_vs_zero_shot"], (int, float))
                        and isinstance(extra_tool_calls, (int, float))
                        and extra_tool_calls != 0
                    ):
                        row["accuracy_gain_per_extra_tool_call"] = row["accuracy_gain_vs_zero_shot"] / extra_tool_calls
                    if (
                        isinstance(row["accuracy_gain_vs_zero_shot"], (int, float))
                        and isinstance(row["cost_delta_vs_zero_shot_usd"], (int, float))
                        and row["cost_delta_vs_zero_shot_usd"] != 0
                    ):
                        row["accuracy_gain_per_extra_usd"] = row["accuracy_gain_vs_zero_shot"] / row["cost_delta_vs_zero_shot_usd"]

        rows.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
