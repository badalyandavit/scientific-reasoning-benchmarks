from __future__ import annotations

import pytest

from src.eval.summary import (
    build_prediction_summary,
    finalize_per_subject,
    finalize_summary_state,
)


def test_prediction_summary_accumulates_modes_tokens_tools_and_error_types() -> None:
    rows = [
        {
            "subject": "algebra",
            "answer_mode": "mcq",
            "answer_letter": "A",
            "pred_label": "A",
            "parsed": True,
            "correct": True,
            "latency_s": 1.0,
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            "tool_metrics": {
                "total_calls": 1,
                "success_calls": 1,
                "used_any": True,
                "tool_time_s": 0.25,
                "by_name": {"retrieval": {"count": 1, "success": 1, "time_s": 0.25}},
            },
            "error_type": "ok",
        },
        {
            "subject": "algebra",
            "answer_mode": "mcq",
            "answer_letter": "B",
            "pred_label": "A",
            "parsed": True,
            "correct": False,
            "latency_s": 3.0,
            "usage": {"input_tokens": 20, "output_tokens": 4, "total_tokens": 24},
            "error_type": "logic_failure",
        },
    ]

    global_state, per_subject_state = build_prediction_summary(rows)
    summary = finalize_summary_state(global_state)
    subjects = finalize_per_subject(per_subject_state)
    detailed_summary = finalize_summary_state(global_state, detailed=True)
    detailed_subjects = finalize_per_subject(per_subject_state, detailed=True)

    assert summary["all"]["total"] == 2
    assert summary["all"]["accuracy"] == 0.5
    assert summary["all"]["latency_s"]["mean"] == 2.0
    assert summary["all"]["tokens"] == {
        "avg_input_tokens": 15.0,
        "avg_output_tokens": 3.0,
        "avg_total_tokens": 18.0,
    }
    assert summary["ok"]["accuracy"] == 1.0
    assert summary["non_ok"]["accuracy"] == 0.0
    assert summary["by_error_type"]["logic_failure"]["total"] == 1
    assert summary["all"]["tools"]["tool_calls"] == 1
    assert summary["all"]["tools"]["tool_usage_rate"] == 0.5
    assert summary["all"]["prf"]["macro_f1"] == pytest.approx((2 / 3 + 0.0) / 2)
    assert "tool_by_name" not in summary["all"]["tools"]
    assert "per_class" not in summary["all"]["prf"]
    assert subjects["algebra"]["total"] == 2
    assert subjects["algebra"]["accuracy"] == 0.5

    assert detailed_summary["all"]["tools"]["tool_by_name"]["retrieval"]["success_rate"] == pytest.approx(1.0)
    assert detailed_summary["all"]["prf"]["per_class"]
    assert detailed_subjects["algebra"]["all"]["total"] == 2
