from __future__ import annotations

from typing import Any

from src.utils.stats import distribution_summary


def _acc(n_correct: int, n_total: int) -> float:
    if n_total <= 0:
        return 0.0
    return n_correct / n_total


def _init_prf_state() -> dict[str, dict[str, int]]:
    return {"tp": {}, "pred": {}, "true": {}}


def _increment(counter: dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


def _update_prf(state: dict[str, dict[str, int]], y_true: str | None, y_pred: str | None) -> None:
    if y_true is None:
        return
    _increment(state["true"], y_true)
    if y_pred is None:
        return
    _increment(state["pred"], y_pred)
    if y_pred == y_true:
        _increment(state["tp"], y_true)


def _prf_from_state(state: dict[str, dict[str, int]], *, include_per_class: bool = True) -> dict[str, Any] | None:
    labels = sorted(set(state["true"]) | set(state["pred"]) | set(state["tp"]))
    if not labels:
        return None

    per_class = []
    precs = []
    recs = []
    f1s = []
    weighted_precs = []
    weighted_f1s = []
    total_support = sum(state["true"].values())
    total_correct = sum(state["tp"].values())

    for label in labels:
        tp = state["tp"].get(label, 0)
        pred = state["pred"].get(label, 0)
        true = state["true"].get(label, 0)

        prec = tp / pred if pred > 0 else 0.0
        rec = tp / true if true > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class.append(
            {
                "class": label,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": true,
            }
        )
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        weighted_precs.append(prec * true)
        weighted_f1s.append(f1 * true)

    class_count = len(labels)
    summary: dict[str, Any] = {
        "macro_precision": sum(precs) / class_count,
        "macro_recall": sum(recs) / class_count,
        "macro_f1": sum(f1s) / class_count,
        "balanced_accuracy": sum(recs) / class_count,
        "weighted_precision": (sum(weighted_precs) / total_support) if total_support > 0 else 0.0,
        "weighted_recall": (total_correct / total_support) if total_support > 0 else 0.0,
        "weighted_f1": (sum(weighted_f1s) / total_support) if total_support > 0 else 0.0,
    }
    if include_per_class:
        summary["per_class"] = per_class
    return summary


def _new_bucket() -> dict[str, Any]:
    return {
        "total": 0,
        "parsed": 0,
        "correct": 0,
        "invalid": 0,
        "scored": 0,
        "unscored": 0,
        "prf": _init_prf_state(),
        "by_mode": {},
        "latencies": [],
        "tok_in": 0,
        "tok_out": 0,
        "tok_total": 0,
        "tok_counted": 0,
        "tool_calls": 0,
        "tool_calls_success": 0,
        "tool_calls_error": 0,
        "tool_calls_skipped": 0,
        "tool_usage_examples": 0,
        "tool_time_s": [],
        "tool_by_name": {},
    }


def new_summary_state() -> dict[str, Any]:
    return {
        "all": _new_bucket(),
        "ok": _new_bucket(),
        "non_ok": _new_bucket(),
        "by_error_type": {},
    }


def _bucket_for_error_type(st: dict[str, Any], error_type: str) -> dict[str, Any]:
    et = (error_type or "unknown").strip() or "unknown"
    if et not in st["by_error_type"]:
        st["by_error_type"][et] = _new_bucket()
    return st["by_error_type"][et]


def _update_tool_bucket(b: dict[str, Any], tool_metrics: dict[str, Any] | None) -> None:
    if not tool_metrics:
        return
    b["tool_calls"] += int(tool_metrics.get("total_calls", 0) or 0)
    b["tool_calls_success"] += int(tool_metrics.get("success_calls", 0) or 0)
    b["tool_calls_error"] += int(tool_metrics.get("error_calls", 0) or 0)
    b["tool_calls_skipped"] += int(tool_metrics.get("skipped_calls", 0) or 0)
    if tool_metrics.get("used_any"):
        b["tool_usage_examples"] += 1
    if tool_metrics.get("tool_time_s") is not None:
        b["tool_time_s"].append(float(tool_metrics["tool_time_s"]))

    by_name = tool_metrics.get("by_name", {}) or {}
    for name, stats in by_name.items():
        if not isinstance(name, str):
            continue
        agg = b["tool_by_name"].setdefault(
            name,
            {"count": 0, "success": 0, "error": 0, "skipped": 0, "time_s": 0.0},
        )
        agg["count"] += int(stats.get("count", 0) or 0)
        agg["success"] += int(stats.get("success", 0) or 0)
        agg["error"] += int(stats.get("error", 0) or 0)
        agg["skipped"] += int(stats.get("skipped", 0) or 0)
        agg["time_s"] += float(stats.get("time_s", 0.0) or 0.0)


def _update_bucket(
    b: dict[str, Any],
    *,
    answer_mode: str,
    parsed: bool,
    correct: bool | None,
    gold_label: str | None,
    pred_label: str | None,
    latency_s: float,
    usage: dict[str, int] | None,
    tool_metrics: dict[str, Any] | None,
) -> None:
    b["total"] += 1
    b["latencies"].append(latency_s)
    b["by_mode"][answer_mode] = b["by_mode"].get(answer_mode, 0) + 1

    if parsed:
        b["parsed"] += 1
    else:
        b["invalid"] += 1

    if correct is None:
        b["unscored"] += 1
    else:
        b["scored"] += 1
        if correct:
            b["correct"] += 1

    if answer_mode == "mcq":
        _update_prf(b["prf"], gold_label, pred_label)

    if usage is not None:
        b["tok_in"] += int(usage.get("input_tokens", 0) or 0)
        b["tok_out"] += int(usage.get("output_tokens", 0) or 0)
        b["tok_total"] += int(usage.get("total_tokens", 0) or 0)
        b["tok_counted"] += 1

    _update_tool_bucket(b, tool_metrics)


def _finalize_bucket(
    b: dict[str, Any],
    *,
    detailed: bool = False,
    include_latency: bool = True,
    include_tokens: bool = True,
    include_tools: bool = True,
    include_prf: bool = True,
) -> dict[str, Any]:
    lat = [float(x) for x in b["latencies"]]
    tool_lat = [float(x) for x in b["tool_time_s"]]
    tok_avg = None
    if b["tok_counted"] > 0:
        tok_avg = {
            "avg_input_tokens": b["tok_in"] / b["tok_counted"],
            "avg_output_tokens": b["tok_out"] / b["tok_counted"],
            "avg_total_tokens": b["tok_total"] / b["tok_counted"],
        }

    tool_summary = None
    if b["tool_calls"] > 0 or b["tool_usage_examples"] > 0:
        tool_by_name = {}
        for name, stats in sorted(b["tool_by_name"].items()):
            count = stats["count"]
            tool_by_name[name] = {
                "count": count,
                "success": stats["success"],
                "error": stats["error"],
                "skipped": stats["skipped"],
                "success_rate": _acc(stats["success"], count),
                "avg_time_s": (stats["time_s"] / count) if count > 0 else 0.0,
            }
        tool_summary = {
            "tool_calls": b["tool_calls"],
            "tool_calls_success": b["tool_calls_success"],
            "tool_calls_error": b["tool_calls_error"],
            "tool_calls_skipped": b["tool_calls_skipped"],
            "tool_calls_per_example": _acc(b["tool_calls"], b["total"]),
            "tool_usage_rate": _acc(b["tool_usage_examples"], b["total"]),
            "tool_time_s": distribution_summary(tool_lat),
        }
        if detailed:
            tool_summary["tool_by_name"] = tool_by_name

    prf = _prf_from_state(b["prf"], include_per_class=detailed)
    scored_accuracy = _acc(b["correct"], b["scored"]) if b["scored"] > 0 else None
    answer_mode_counts = dict(sorted(b["by_mode"].items()))

    if detailed:
        return {
            "total": b["total"],
            "parsed": b["parsed"],
            "invalid": b["invalid"],
            "correct": b["correct"],
            "scored": b["scored"],
            "unscored": b["unscored"],
            "accuracy": _acc(b["correct"], b["total"]),
            "scored_accuracy": scored_accuracy,
            "parse_rate": _acc(b["parsed"], b["total"]),
            "invalid_rate": _acc(b["invalid"], b["total"]),
            "answer_mode_counts": answer_mode_counts,
            "prf": prf,
            "latency_s": distribution_summary(lat),
            "tokens": tok_avg,
            "tools": tool_summary,
        }

    out: dict[str, Any] = {
        "total": b["total"],
        "parsed": b["parsed"],
        "correct": b["correct"],
        "accuracy": _acc(b["correct"], b["total"]),
        "parse_rate": _acc(b["parsed"], b["total"]),
        "invalid": b["invalid"],
        "invalid_rate": _acc(b["invalid"], b["total"]),
    }
    if b["unscored"] > 0 or b["scored"] != b["total"]:
        out["scored"] = b["scored"]
        out["unscored"] = b["unscored"]
        out["scored_accuracy"] = scored_accuracy
    if answer_mode_counts:
        out["answer_mode_counts"] = answer_mode_counts
    if include_prf and prf is not None:
        out["prf"] = prf
    if include_latency and b["total"] > 0:
        out["latency_s"] = distribution_summary(lat)
    if include_tokens and tok_avg is not None:
        out["tokens"] = tok_avg
    if include_tools and tool_summary is not None:
        out["tools"] = tool_summary
    return out


def _should_include_error_breakdowns(st: dict[str, Any], *, detailed: bool) -> bool:
    if detailed:
        return True
    keys = [str(key) for key, bucket in st["by_error_type"].items() if bucket["total"] > 0]
    if len(keys) > 1:
        return True
    return bool(keys and keys[0] not in {"ok", "unknown"})


def finalize_summary_state(st: dict[str, Any], *, detailed: bool = False) -> dict[str, Any]:
    out = {
        "all": _finalize_bucket(st["all"], detailed=detailed),
    }
    if detailed or (st["ok"]["total"] > 0 and st["non_ok"]["total"] > 0):
        out["ok"] = _finalize_bucket(st["ok"], detailed=detailed)
        out["non_ok"] = _finalize_bucket(st["non_ok"], detailed=detailed)
    if _should_include_error_breakdowns(st, detailed=detailed):
        out["by_error_type"] = {}
        for key in sorted(st["by_error_type"].keys()):
            if detailed or st["by_error_type"][key]["total"] > 0:
                out["by_error_type"][key] = _finalize_bucket(st["by_error_type"][key], detailed=detailed)
    return out


def _optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def accumulate_prediction_row(
    row: dict[str, Any],
    *,
    global_state: dict[str, Any],
    per_subject_state: dict[str, dict[str, Any]],
) -> None:
    answer_mode = str(row.get("answer_mode", "mcq") or "mcq")
    parsed = bool(row.get("parsed", False))
    correct = row.get("correct") if isinstance(row.get("correct"), bool) else None
    latency_s = float(row.get("latency_s", 0.0) or 0.0)
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else None
    tool_metrics = row.get("tool_metrics") if isinstance(row.get("tool_metrics"), dict) else None
    error_type = str(row.get("error_type", "") or "").strip()
    is_ok = error_type == "ok"

    gold_label = _optional_str(row.get("answer_letter"))
    pred_label = _optional_str(row.get("pred_label"))

    for bucket in (
        global_state["all"],
        global_state["ok"] if is_ok else global_state["non_ok"],
        _bucket_for_error_type(global_state, error_type),
    ):
        _update_bucket(
            bucket,
            answer_mode=answer_mode,
            parsed=parsed,
            correct=correct,
            gold_label=gold_label,
            pred_label=pred_label,
            latency_s=latency_s,
            usage=usage,
            tool_metrics=tool_metrics,
        )

    subject = str(row.get("subject", "") or "unknown")
    subject_state = per_subject_state.setdefault(subject, new_summary_state())
    for bucket in (
        subject_state["all"],
        subject_state["ok"] if is_ok else subject_state["non_ok"],
        _bucket_for_error_type(subject_state, error_type),
    ):
        _update_bucket(
            bucket,
            answer_mode=answer_mode,
            parsed=parsed,
            correct=correct,
            gold_label=gold_label,
            pred_label=pred_label,
            latency_s=latency_s,
            usage=usage,
            tool_metrics=tool_metrics,
        )


def build_prediction_summary(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    global_state = new_summary_state()
    per_subject_state: dict[str, dict[str, Any]] = {}
    for row in rows:
        accumulate_prediction_row(row, global_state=global_state, per_subject_state=per_subject_state)
    return global_state, per_subject_state


def finalize_per_subject(per_subject_state: dict[str, dict[str, Any]], *, detailed: bool = False) -> dict[str, Any]:
    if detailed:
        return {
            key: finalize_summary_state(value, detailed=True)
            for key, value in sorted(per_subject_state.items(), key=lambda item: item[0])
        }
    return {
        key: _finalize_bucket(
            value["all"],
            detailed=False,
            include_latency=False,
            include_tokens=False,
            include_tools=False,
            include_prf=False,
        )
        for key, value in sorted(per_subject_state.items(), key=lambda item: item[0])
    }
