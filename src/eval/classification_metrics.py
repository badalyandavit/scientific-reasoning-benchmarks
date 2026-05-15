from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.utils.io import write_json


_INDEX_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _label_from_index(value: object) -> str | None:
    if not isinstance(value, int):
        return None
    if value < 0 or value >= len(_INDEX_LABELS):
        return None
    return _INDEX_LABELS[value]


def _clean_label(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    label = value.strip().upper()
    return label or None


def _true_label(row: dict[str, Any]) -> str | None:
    for key in ("answer_letter", "reference_answer"):
        label = _clean_label(row.get(key))
        if label:
            return label
    label = _label_from_index(row.get("answer_idx"))
    if label:
        return label
    return _label_from_index(row.get("answer"))


def _pred_label(row: dict[str, Any]) -> str | None:
    return _clean_label(row.get("pred_label") or row.get("predicted_answer"))


def _label_space(rows: list[dict[str, Any]]) -> list[str]:
    labels: set[str] = set()
    for row in rows:
        row_space = row.get("label_space")
        if isinstance(row_space, list):
            labels.update(label for label in (_clean_label(item) for item in row_space) if label)
        true = _true_label(row)
        pred = _pred_label(row)
        if true:
            labels.add(true)
        if pred:
            labels.add(pred)
    return sorted(labels)


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2


def _population_std(values: list[float]) -> float | None:
    mean = _mean(values)
    if mean is None:
        return None
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def balance_report(rows: list[dict[str, Any]], *, group_field: str) -> dict[str, Any]:
    counts = Counter(str(row.get(group_field, "") or "unknown") for row in rows)
    values = list(counts.values())
    total = sum(values)
    mean = _mean([float(value) for value in values])
    std = _population_std([float(value) for value in values])
    return {
        "field": group_field,
        "total": total,
        "groups": len(counts),
        "min": min(values) if values else 0,
        "median": _median([float(value) for value in values]),
        "mean": mean,
        "max": max(values) if values else 0,
        "max_min_ratio": _safe_div(max(values), min(values)) if values else 0.0,
        "coefficient_of_variation": _safe_div(std or 0.0, mean or 0.0),
        "counts": dict(sorted(counts.items())),
        "shares": {key: value / total for key, value in sorted(counts.items())} if total else {},
    }


def classification_report(rows: list[dict[str, Any]], *, name: str | None = None, path: str | None = None) -> dict[str, Any]:
    labels = _label_space(rows)
    true_counts = Counter()
    pred_counts = Counter()
    tp_counts = Counter()
    confusion: dict[str, Counter[str]] = {label: Counter() for label in labels}
    subject_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0, "parsed": 0, "invalid": 0})
    invalid_prediction_count = 0
    correct_count = 0
    parsed_count = 0
    classified_rows = 0

    for row in rows:
        if str(row.get("answer_mode", "mcq") or "mcq") != "mcq":
            continue
        true = _true_label(row)
        if true is None:
            continue
        pred = _pred_label(row)
        parsed = bool(row.get("parsed", pred is not None))
        correct = bool(row.get("correct")) if isinstance(row.get("correct"), bool) else pred == true
        subject = str(row.get("subject", "") or "unknown")

        classified_rows += 1
        true_counts[true] += 1
        subject_counts[subject]["total"] += 1
        if parsed:
            parsed_count += 1
            subject_counts[subject]["parsed"] += 1
        else:
            subject_counts[subject]["invalid"] += 1
        if correct:
            correct_count += 1
            subject_counts[subject]["correct"] += 1

        if pred is None or pred not in labels:
            invalid_prediction_count += 1
            confusion.setdefault(true, Counter())["<invalid>"] += 1
            continue
        pred_counts[pred] += 1
        confusion.setdefault(true, Counter())[pred] += 1
        if pred == true:
            tp_counts[true] += 1

    per_class = []
    precisions = []
    recalls = []
    f1s = []
    weighted_precisions = []
    weighted_f1s = []
    total_support = sum(true_counts.values())

    for label in labels:
        tp = tp_counts[label]
        support = true_counts[label]
        predicted = pred_counts[label]
        precision = _safe_div(tp, predicted)
        recall = _safe_div(tp, support)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class.append(
            {
                "class": label,
                "support": support,
                "predicted": predicted,
                "true_positive": tp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        weighted_precisions.append(precision * support)
        weighted_f1s.append(f1 * support)

    subject_rows = []
    subject_accuracies = []
    for subject, stats in sorted(subject_counts.items()):
        total = stats["total"]
        accuracy = _safe_div(stats["correct"], total)
        subject_rows.append(
            {
                "subject": subject,
                "total": total,
                "correct": stats["correct"],
                "accuracy": accuracy,
                "parse_rate": _safe_div(stats["parsed"], total),
                "invalid": stats["invalid"],
            }
        )
        subject_accuracies.append(accuracy)

    class_count = len(labels)
    report = {
        "name": name,
        "path": path,
        "rows": len(rows),
        "classified_rows": classified_rows,
        "labels": labels,
        "accuracy": _safe_div(correct_count, classified_rows),
        "parse_rate": _safe_div(parsed_count, classified_rows),
        "invalid_predictions": invalid_prediction_count,
        "macro_precision": _safe_div(sum(precisions), class_count),
        "macro_recall": _safe_div(sum(recalls), class_count),
        "macro_f1": _safe_div(sum(f1s), class_count),
        "balanced_accuracy": _safe_div(sum(recalls), class_count),
        "weighted_precision": _safe_div(sum(weighted_precisions), total_support),
        "weighted_recall": _safe_div(correct_count, total_support),
        "weighted_f1": _safe_div(sum(weighted_f1s), total_support),
        "subject_macro_accuracy": _mean(subject_accuracies),
        "subject_accuracy_std": _population_std(subject_accuracies),
        "subject_min_accuracy": min(subject_accuracies) if subject_accuracies else None,
        "subject_max_accuracy": max(subject_accuracies) if subject_accuracies else None,
        "per_class": per_class,
        "per_subject": subject_rows,
        "confusion_matrix": {
            true: {pred: confusion.get(true, Counter()).get(pred, 0) for pred in [*labels, "<invalid>"]}
            for true in labels
        },
    }
    return report


def _resolve_prediction_paths(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            direct = path / "predictions.jsonl"
            if direct.exists():
                paths.append(direct)
            else:
                paths.extend(sorted(path.rglob("predictions.jsonl")))
        else:
            paths.append(path)
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def _run_name(path: Path) -> str:
    try:
        return str(path.parent.relative_to("outputs"))
    except ValueError:
        return path.parent.name


def _percent(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.2f}%"


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Classification Metrics Report",
        "",
        "This report is computed offline from saved prediction files; it does not rerun model inference.",
        "",
        "## Metric Rationale",
        "",
        "- Accuracy is retained as the primary metric because MMLU-Redux is a single-label multiple-choice task and the OK-filtered test set is reasonably balanced by subject.",
        "- Subject macro accuracy gives each subject equal weight, checking that aggregate accuracy is not driven by larger subjects.",
        "- Macro F1 and balanced accuracy evaluate multiclass answer-label behavior across A/B/C/D without letting common labels dominate.",
        "- Weighted F1 is included as a support-weighted multiclass quality check that remains comparable to the overall data distribution.",
        "",
    ]

    dataset = report.get("dataset") or {}
    subject_balance = dataset.get("subject_balance") if isinstance(dataset, dict) else None
    label_balance = dataset.get("answer_label_balance") if isinstance(dataset, dict) else None
    if isinstance(subject_balance, dict):
        lines.extend(
            [
                "## Dataset Subject Balance",
                "",
                f"Rows: {subject_balance.get('total', 0)}; subjects: {subject_balance.get('groups', 0)}; "
                f"min/median/mean/max per subject: {subject_balance.get('min', 0)}/"
                f"{subject_balance.get('median', 0):.1f}/{subject_balance.get('mean', 0):.2f}/"
                f"{subject_balance.get('max', 0)}; max/min ratio: {subject_balance.get('max_min_ratio', 0):.2f}.",
                "",
                "| Subject | Count | Share |",
                "|---|---:|---:|",
            ]
        )
        counts = subject_balance.get("counts", {})
        shares = subject_balance.get("shares", {})
        if isinstance(counts, dict) and isinstance(shares, dict):
            for subject, count in counts.items():
                lines.append(f"| {subject} | {count} | {_percent(float(shares.get(subject, 0.0)))} |")
        lines.append("")

    if isinstance(label_balance, dict):
        lines.extend(["## Answer Label Balance", "", "| Label | Count | Share |", "|---|---:|---:|"])
        counts = label_balance.get("counts", {})
        shares = label_balance.get("shares", {})
        if isinstance(counts, dict) and isinstance(shares, dict):
            for label, count in counts.items():
                lines.append(f"| {label} | {count} | {_percent(float(shares.get(label, 0.0)))} |")
        lines.append("")

    lines.extend(
        [
            "## Run-Level Metrics",
            "",
            "| Run | Accuracy | Subject Macro Acc. | Macro F1 | Weighted F1 | Balanced Acc. | Parse Rate | Invalid |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in report.get("runs", []):
        lines.append(
            "| "
            f"{run.get('name')} | "
            f"{_percent(run.get('accuracy'))} | "
            f"{_percent(run.get('subject_macro_accuracy'))} | "
            f"{_percent(run.get('macro_f1'))} | "
            f"{_percent(run.get('weighted_f1'))} | "
            f"{_percent(run.get('balanced_accuracy'))} | "
            f"{_percent(run.get('parse_rate'))} | "
            f"{run.get('invalid_predictions', 0)} |"
        )
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute offline multiclass metrics from saved prediction files.")
    parser.add_argument("--dataset_path", type=str, default=None, help="Optional JSONL dataset used for balance reporting.")
    parser.add_argument("--predictions", nargs="+", required=True, help="Prediction files or directories containing predictions.jsonl.")
    parser.add_argument("--out_dir", type=str, default="reports/classification_metrics")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    prediction_paths = _resolve_prediction_paths(args.predictions)
    if not prediction_paths:
        raise FileNotFoundError("No predictions.jsonl files found.")

    report: dict[str, Any] = {"dataset": None, "runs": []}
    if args.dataset_path:
        dataset_path = Path(args.dataset_path)
        dataset_rows = _load_jsonl(dataset_path)
        report["dataset"] = {
            "path": str(dataset_path),
            "rows": len(dataset_rows),
            "subject_balance": balance_report(dataset_rows, group_field="subject"),
            "answer_label_balance": balance_report(
                [{"answer_label": _true_label(row) or "unknown"} for row in dataset_rows],
                group_field="answer_label",
            ),
        }

    for prediction_path in prediction_paths:
        if not prediction_path.exists():
            raise FileNotFoundError(f"predictions file not found: {prediction_path}")
        rows = _load_jsonl(prediction_path)
        report["runs"].append(classification_report(rows, name=_run_name(prediction_path), path=str(prediction_path)))

    json_path = out_dir / "classification_metrics.json"
    md_path = out_dir / "classification_metrics.md"
    write_json(json_path, report)
    _write_markdown(md_path, report)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
