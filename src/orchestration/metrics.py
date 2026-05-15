from __future__ import annotations

from typing import Any


def merge_tool_metrics(metrics_list: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    combined: dict[str, Any] = {
        "total_calls": 0,
        "success_calls": 0,
        "error_calls": 0,
        "skipped_calls": 0,
        "used_any": False,
        "tool_time_s": 0.0,
        "llm_time_s": 0.0,
        "total_time_s": 0.0,
        "by_name": {},
    }
    saw = False
    for metrics in metrics_list:
        if not metrics:
            continue
        saw = True
        combined["total_calls"] += int(metrics.get("total_calls", 0) or 0)
        combined["success_calls"] += int(metrics.get("success_calls", 0) or 0)
        combined["error_calls"] += int(metrics.get("error_calls", 0) or 0)
        combined["skipped_calls"] += int(metrics.get("skipped_calls", 0) or 0)
        combined["tool_time_s"] += float(metrics.get("tool_time_s", 0.0) or 0.0)
        combined["llm_time_s"] += float(metrics.get("llm_time_s", 0.0) or 0.0)
        combined["total_time_s"] += float(metrics.get("total_time_s", 0.0) or 0.0)
        if metrics.get("used_any"):
            combined["used_any"] = True

        by_name = metrics.get("by_name", {}) or {}
        for name, stats in by_name.items():
            if not isinstance(name, str) or not isinstance(stats, dict):
                continue
            agg = combined["by_name"].setdefault(
                name,
                {"count": 0, "success": 0, "error": 0, "skipped": 0, "time_s": 0.0},
            )
            agg["count"] += int(stats.get("count", 0) or 0)
            agg["success"] += int(stats.get("success", 0) or 0)
            agg["error"] += int(stats.get("error", 0) or 0)
            agg["skipped"] += int(stats.get("skipped", 0) or 0)
            agg["time_s"] += float(stats.get("time_s", 0.0) or 0.0)

    return combined if saw else None


__all__ = ["merge_tool_metrics"]
