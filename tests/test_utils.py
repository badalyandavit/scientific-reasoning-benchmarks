from __future__ import annotations

import json

import pytest

from src.utils.io import append_jsonl, ensure_dir, write_json, write_json_atomic, write_jsonl
from src.utils.stats import distribution_summary, mean, percentile
from src.utils.text import normalize_answer_text, sanitize_transport_text


def test_json_helpers_write_parent_dirs_and_jsonl_rows(tmp_path) -> None:
    out_dir = ensure_dir(tmp_path / "nested")
    json_path = out_dir / "payload.json"
    jsonl_path = out_dir / "rows.jsonl"

    write_json(json_path, {"name": "alpha"})
    appended = append_jsonl(jsonl_path, {"row": 1})
    appended += append_jsonl(jsonl_path, [{"row": 2}, {"row": 3}])

    assert json.loads(json_path.read_text(encoding="utf-8")) == {"name": "alpha"}
    assert appended == 3
    assert [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()] == [
        {"row": 1},
        {"row": 2},
        {"row": 3},
    ]


def test_write_jsonl_respects_overwrite_flag(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"

    assert write_jsonl(path, [{"x": 1}], overwrite=False) == 1
    with pytest.raises(FileExistsError):
        write_jsonl(path, [{"x": 2}], overwrite=False)

    assert write_jsonl(path, {"x": 3}, overwrite=True) == 1
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [{"x": 3}]


def test_atomic_json_and_text_helpers(tmp_path) -> None:
    path = tmp_path / "cache" / "payload.json"

    write_json_atomic(path, {"answer": "42"})

    assert json.loads(path.read_text(encoding="utf-8")) == {"answer": "42"}
    assert normalize_answer_text("42 percent") == "42%"
    assert sanitize_transport_text("ok\x00bad") == "ok bad"


def test_stats_helpers_handle_empty_and_percentiles() -> None:
    values = [1, 2, 3, 4]

    assert mean([]) == 0.0
    assert percentile([], 95) == 0.0
    assert mean(values) == 2.5
    assert percentile(values, 50) == 2.5
    summary = distribution_summary(values)
    assert summary["mean"] == 2.5
    assert summary["p50"] == 2.5
    assert summary["p95"] == pytest.approx(3.85)
