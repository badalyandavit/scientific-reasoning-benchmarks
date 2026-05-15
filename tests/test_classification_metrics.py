from __future__ import annotations

import pytest

from src.eval.classification_metrics import balance_report, classification_report


def test_classification_report_adds_multiclass_and_subject_metrics() -> None:
    rows = [
        {"subject": "math", "answer_mode": "mcq", "answer_letter": "A", "pred_label": "A", "parsed": True, "correct": True},
        {"subject": "math", "answer_mode": "mcq", "answer_letter": "B", "pred_label": "A", "parsed": True, "correct": False},
        {"subject": "history", "answer_mode": "mcq", "answer_letter": "B", "pred_label": "B", "parsed": True, "correct": True},
        {"subject": "history", "answer_mode": "mcq", "answer_letter": "C", "pred_label": None, "parsed": False, "correct": False},
    ]

    report = classification_report(rows, name="demo")

    assert report["accuracy"] == pytest.approx(0.5)
    assert report["parse_rate"] == pytest.approx(0.75)
    assert report["invalid_predictions"] == 1
    assert report["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0.0) / 3)
    assert report["weighted_f1"] == pytest.approx((1 * (2 / 3) + 2 * (2 / 3) + 1 * 0.0) / 4)
    assert report["balanced_accuracy"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert report["subject_macro_accuracy"] == pytest.approx(0.5)
    assert report["confusion_matrix"]["C"]["<invalid>"] == 1


def test_balance_report_records_counts_and_shares() -> None:
    report = balance_report(
        [{"subject": "a"}, {"subject": "a"}, {"subject": "b"}],
        group_field="subject",
    )

    assert report["total"] == 3
    assert report["groups"] == 2
    assert report["counts"] == {"a": 2, "b": 1}
    assert report["shares"]["a"] == pytest.approx(2 / 3)
