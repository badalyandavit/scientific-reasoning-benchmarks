from __future__ import annotations

import json

from src.benchmark_support.choices import choice_index_from_answer, parse_choice_label
from src.benchmarks.gpqa import GPQATask
from src.benchmarks.mmlu_redux import _list_subjects
from src.benchmarks.registry import get_task
from src.utils.io import write_jsonl
from scripts.dataset.download_mmlu_redux_dataset import _to_jsonl_row


def test_choice_helpers_parse_labels_and_answer_text() -> None:
    choices = ["hydrogen", "helium", "oxygen"]

    assert parse_choice_label("Answer: B", ["A", "B", "C"]) == "B"
    assert parse_choice_label("B\nbecause helium is inert", ["A", "B", "C"]) == "B"
    assert parse_choice_label("Reasoning first.\n\nAnswer: C", ["A", "B", "C"]) == "C"
    assert parse_choice_label("Reasoning first. The correct answer is B.", ["A", "B", "C"]) == "B"
    assert parse_choice_label("The correct answer is A. Actually, the answer is B.", ["A", "B", "C"]) is None
    assert choice_index_from_answer("helium", choices, ["A", "B", "C"]) == 1
    assert choice_index_from_answer("C", choices, ["A", "B", "C"]) == 2
    assert choice_index_from_answer("not present", choices, ["A", "B", "C"]) is None


def test_jsonl_task_respects_optional_split_metadata(tmp_path) -> None:
    dataset_path = tmp_path / "rows.jsonl"
    write_jsonl(
        dataset_path,
        [
            {
                "id": "train-row",
                "query": "train?",
                "answer": "yes",
                "metadata": {"split": "train"},
            },
            {
                "id": "test-row",
                "query": "test?",
                "answer": "yes",
                "metadata": {"split": "test"},
            },
            {
                "id": "all-splits-row",
                "query": "all?",
                "answer": "yes",
            },
        ],
    )

    task = get_task("jsonl", dataset_path=str(dataset_path), dataset_format="native")
    examples = list(task.iter_examples("test"))

    assert [example.example_id for example in examples] == ["test-row", "all-splits-row"]


def test_mmlu_redux_download_rows_match_local_jsonl_schema(tmp_path) -> None:
    row = _to_jsonl_row(
        "abstract_algebra",
        3,
        {
            "question": "Pick identity.",
            "choices": ["0", "1", "2", "3"],
            "answer": 1,
            "error_type": "ok",
            "source": "unit-test",
            "correct_answer": "1",
            "potential_reason": "identity element",
        },
        split="test",
    )
    assert row is not None
    assert row["id"] == "mmlu_redux_test_abstract_algebra_3"
    assert "error_type" not in row
    assert row["metadata"] == {
        "error_type": "ok",
        "source_index": 3,
        "source_subject": "abstract_algebra",
        "source_task": "mmlu_redux",
        "split": "test",
        "source": "unit-test",
        "correct_answer": "1",
        "potential_reason": "identity element",
    }

    dataset_path = tmp_path / "mmlu_redux_local.jsonl"
    write_jsonl(dataset_path, [row])
    task = get_task("jsonl", dataset_path=str(dataset_path), dataset_format="mmlu_redux")

    [example] = list(task.iter_examples("test"))
    assert example.example_id == "mmlu_redux_test_abstract_algebra_3"
    assert example.subject == "abstract_algebra"
    assert example.answer_idx == 1
    assert example.meta["source_task"] == "mmlu_redux"

    local_mmlu_task = get_task("mmlu_redux", dataset_path=str(dataset_path))
    [local_example] = list(local_mmlu_task.iter_examples("test"))
    assert local_mmlu_task.name == "mmlu_redux"
    assert local_example.example_id == "mmlu_redux_test_abstract_algebra_3"
    assert local_example.meta["error_type"] == "ok"


def test_jsonl_task_preserves_unicode_line_separator_inside_json_string(tmp_path) -> None:
    dataset_path = tmp_path / "mmlu_redux_raw_unicode.jsonl"
    row = {
        "id": "mmlu_redux_test_management_89",
        "question": "Functional structures help to create\u0085...",
        "choices": ["teamwork", "specialisation", "project work groups", "multi-skilled employees"],
        "answer": 1,
        "subject": "management",
        "metadata": {"error_type": "ok", "split": "test"},
    }
    dataset_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    task = get_task("mmlu_redux", dataset_path=str(dataset_path))
    [example] = list(task.iter_examples("test"))

    assert example.example_id == "mmlu_redux_test_management_89"
    assert "Functional structures help to create\u0085..." in example.question
    assert example.answer_idx == 1


def test_gpqa_task_accepts_answer_text_and_subject_limits(monkeypatch) -> None:
    rows = [
        {
            "id": "a",
            "subdomain": "physics",
            "question": "Pick noble gas.",
            "choices": ["Hydrogen", "Helium", "Oxygen", "Carbon"],
            "answer": "Helium",
        },
        {
            "id": "b",
            "subdomain": "physics",
            "question": "Pick oxygen.",
            "choices": ["Hydrogen", "Helium", "Oxygen", "Carbon"],
            "answer": "C",
        },
    ]

    monkeypatch.setattr("src.benchmarks.gpqa.load_dataset", lambda *args, **kwargs: rows)

    task = GPQATask(cache_dir=None)
    examples = list(task.iter_examples("test", max_per_subject=1))

    assert len(examples) == 1
    assert examples[0].example_id == "a"
    assert examples[0].answer_idx == 1
    assert examples[0].answer_letter() == "B"


def test_mmlu_redux_lists_cached_subjects_when_hf_config_lookup_fails(tmp_path, monkeypatch) -> None:
    cache_root = tmp_path / "datasets" / "edinburgh-dawg___mmlu-redux-2.0"
    (cache_root / "z_subject" / "0.0.0").mkdir(parents=True)
    (cache_root / "a_subject" / "0.0.0").mkdir(parents=True)

    def fail_config_lookup(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr("src.benchmarks.mmlu_redux.get_dataset_config_names", fail_config_lookup)

    assert _list_subjects("edinburgh-dawg/mmlu-redux-2.0", str(tmp_path / "datasets")) == [
        "a_subject",
        "z_subject",
    ]


def test_mmlu_redux_prefers_cached_subjects_over_default_config(tmp_path, monkeypatch) -> None:
    cache_root = tmp_path / "datasets" / "edinburgh-dawg___mmlu-redux-2.0"
    (cache_root / "abstract_algebra" / "0.0.0").mkdir(parents=True)

    monkeypatch.setattr(
        "src.benchmarks.mmlu_redux.get_dataset_config_names",
        lambda *args, **kwargs: ["default"],
    )

    assert _list_subjects("edinburgh-dawg/mmlu-redux-2.0", str(tmp_path / "datasets")) == [
        "abstract_algebra",
    ]
