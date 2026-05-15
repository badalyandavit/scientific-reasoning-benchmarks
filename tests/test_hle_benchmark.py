from __future__ import annotations

import json

import pytest

from src.benchmarks.registry import get_task
from src.benchmark_support.loaders import load_jsonl_examples


def _write_jsonl(path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_hle_task_loads_short_answer_and_embedded_multiple_choice(tmp_path) -> None:
    dataset_path = tmp_path / "hle.jsonl"
    _write_jsonl(
        dataset_path,
        [
            {
                "id": "short-1",
                "category": "history",
                "question": "Who wrote the first published computer algorithm?",
                "answer": "Ada Lovelace",
                "reference_aliases": ["Augusta Ada King"],
            },
            {
                "id": "mc-1",
                "category": "math",
                "answer_type": "multipleChoice",
                "question": "What is 2 + 2?\n\nAnswer choices:\nA. 3\nB. 4\nC. 5",
                "answer": "B",
            },
        ],
    )

    task = get_task("hle", dataset_path=str(dataset_path))
    examples = list(task.iter_examples("test"))

    assert task.name == "hle"
    assert examples[0].answer_mode == "short_answer"
    assert examples[0].reference_answer == "Ada Lovelace"
    assert examples[0].reference_aliases == ["Augusta Ada King"]
    assert examples[0].reasoning_profile == "hle"

    assert examples[1].answer_mode == "mcq"
    assert examples[1].question == "What is 2 + 2?"
    assert examples[1].choices == ["3", "4", "5"]
    assert examples[1].label_space == ["A", "B", "C"]
    assert examples[1].answer_letter() == "B"

    messages = task.format_messages(examples[1])
    assert messages[1]["content"] == "What is 2 + 2?\n\nOptions:\nA. 3\nB. 4\nC. 5\n\nAnswer:"


def test_hle_task_can_resolve_dataset_from_env(tmp_path, monkeypatch) -> None:
    dataset_path = tmp_path / "hle_env.jsonl"
    _write_jsonl(dataset_path, [{"id": "x", "question": "Answer?", "answer": "42"}])
    monkeypatch.setenv("HLE_DATASET_PATH", str(dataset_path))

    task = get_task("hle")

    assert [example.example_id for example in task.iter_examples("test")] == ["x"]


def test_hle_task_requires_dataset_path(monkeypatch) -> None:
    monkeypatch.delenv("HLE_DATASET_PATH", raising=False)

    with pytest.raises(ValueError, match="task=hle requires"):
        get_task("hle")


def test_hle_loader_accepts_choices_field_without_prompt_duplication(tmp_path) -> None:
    dataset_path = tmp_path / "hle_choices.jsonl"
    _write_jsonl(
        dataset_path,
        [
            {
                "id": "choice-field",
                "question": "Pick the noble gas.",
                "choices": ["Hydrogen", "Helium", "Oxygen"],
                "answer": "Helium",
            }
        ],
    )

    example = load_jsonl_examples(dataset_path, dataset_format="hle")[0]

    assert example.rendered_query() == "Pick the noble gas.\n\nOptions:\nA. Hydrogen\nB. Helium\nC. Oxygen"
    assert example.gold_label == "B"
