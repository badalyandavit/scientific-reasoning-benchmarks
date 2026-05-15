from __future__ import annotations

import json
import threading
import time
from typing import Any

from src.benchmark_support.benchmark import BenchmarkExample, BenchmarkTask
from src.benchmarks.registry import get_task
from src.eval.config import EvalConfig
from src.eval.harness import run_eval
from src.models.base_client import BaseLLMClient, ChatResult, ChatUsage
from src.models.self_consistency import SelfConsistencyClient
from src.utils.io import write_jsonl


class OneExampleTask(BenchmarkTask):
    name = "one_example"

    def iter_examples(
        self,
        split: str,
        max_per_subject: int | None = None,
        filter_error_types: set[str] | None = None,
    ):
        yield BenchmarkExample(
            example_id="ex1",
            subject="math",
            question="2 + 2?",
            choices=["4", "5"],
            answer_idx=0,
            meta={"error_type": "ok"},
        )


class ManyExampleTask(BenchmarkTask):
    name = "many_examples"

    def __init__(self, count: int) -> None:
        self.count = int(count)

    def iter_examples(
        self,
        split: str,
        max_per_subject: int | None = None,
        filter_error_types: set[str] | None = None,
    ):
        for idx in range(self.count):
            yield BenchmarkExample(
                example_id=f"ex{idx}",
                subject="math",
                question=f"{idx} + 1?",
                choices=["1", "2"],
                answer_idx=0,
                meta={"error_type": "ok"},
            )


class FixedClient(BaseLLMClient):
    model_name = "fixed"

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        return ChatResult(
            text="A",
            model=self.model_name,
            usage=ChatUsage(input_tokens=5, output_tokens=1, total_tokens=6),
        )


class TrackingClient(BaseLLMClient):
    model_name = "tracking"

    def __init__(self, *, sleep_s: float = 0.01) -> None:
        self.sleep_s = float(sleep_s)
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.lock = threading.Lock()

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        with self.lock:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.sleep_s)
            return ChatResult(
                text="A",
                model=self.model_name,
                usage=ChatUsage(input_tokens=5, output_tokens=1, total_tokens=6),
            )
        finally:
            with self.lock:
                self.active -= 1


class BatchClient(BaseLLMClient):
    model_name = "batch"
    supports_async_batch = True

    def __init__(self) -> None:
        self.batch_calls = 0
        self.single_calls = 0
        self.max_concurrency_seen: int | None = None

    def chat(self, messages: list[dict[str, object]], **kwargs: Any) -> str:
        return self.chat_with_meta(messages, **kwargs).text

    def chat_with_meta(self, messages: list[dict[str, object]], **kwargs: Any) -> ChatResult:
        self.single_calls += 1
        return ChatResult(text="A", model=self.model_name, usage=ChatUsage(input_tokens=5, output_tokens=1, total_tokens=6))

    def batch_chat_with_meta(
        self,
        messages_batch: list[list[dict[str, object]]],
        *,
        max_concurrency: int = 1,
        **kwargs: Any,
    ) -> list[ChatResult]:
        self.batch_calls += 1
        self.max_concurrency_seen = max_concurrency
        return [
            ChatResult(text="A", model=self.model_name, usage=ChatUsage(input_tokens=5, output_tokens=1, total_tokens=6))
            for _ in messages_batch
        ]


def test_run_eval_writes_predictions_and_summary(tmp_path) -> None:
    summary = run_eval(
        task=OneExampleTask(),
        client=FixedClient(),
        out_dir=str(tmp_path),
        cfg=EvalConfig(max_workers=1),
        resume=False,
        runtime_name="zero_shot",
    )

    preds = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    written_summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))

    assert len(preds) == 1
    assert preds[0]["pred_label"] == "A"
    assert preds[0]["runtime"] == "zero_shot"
    assert preds[0]["correct"] is True
    assert written_summary["schema_version"] == 2
    assert written_summary["summary_format"] == "compact"
    assert written_summary["run_info"]["runtime"] == "zero_shot"
    assert "split" not in written_summary["run_info"]["eval_cfg"]
    assert summary["global"]["all"]["accuracy"] == 1.0
    assert written_summary["run_info"]["models"] == ["fixed"]
    assert written_summary["global"]["all"]["tokens"]["avg_total_tokens"] == 6.0
    assert "tools" not in written_summary["global"]["all"]
    assert written_summary["per_subject"]["math"]["accuracy"] == 1.0


def test_run_eval_records_local_dataset_metadata(tmp_path) -> None:
    dataset_path = tmp_path / "mmlu_redux_ok.jsonl"
    write_jsonl(
        dataset_path,
        [
            {
                "id": "local1",
                "question": "2 + 2?",
                "choices": ["4", "5"],
                "answer": 0,
                "subject": "math",
                "metadata": {"error_type": "ok", "split": "test"},
            }
        ],
    )

    task = get_task("mmlu_redux", dataset_path=str(dataset_path))
    summary = run_eval(
        task=task,
        client=FixedClient(),
        out_dir=str(tmp_path / "out"),
        cfg=EvalConfig(max_workers=1),
        resume=False,
        runtime_name="zero_shot",
    )

    dataset = summary["run_info"]["dataset"]
    assert dataset["path"] == str(dataset_path)
    assert dataset["format"] == "mmlu_redux"
    assert dataset["rows"] == 1
    assert len(dataset["sha256"]) == 64


def test_run_eval_records_runtime_config_and_metadata(tmp_path) -> None:
    client = SelfConsistencyClient(
        inner=FixedClient(),
        samples=3,
        temperature=0.6,
        top_p=0.9,
    )

    summary = run_eval(
        task=OneExampleTask(),
        client=client,
        out_dir=str(tmp_path),
        cfg=EvalConfig(max_workers=1),
        resume=False,
        runtime_name="self_consistency",
    )

    preds = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    runtime_config = summary["run_info"]["runtime_config"]["self_consistency"]

    assert runtime_config == {"samples": 3, "temperature": 0.6, "top_p": 0.9}
    assert preds[0]["runtime_metadata"]["self_consistency"]["samples"] == 3
    assert preds[0]["runtime_metadata"]["self_consistency"]["temperature"] == 0.6
    assert preds[0]["runtime_metadata"]["self_consistency"]["top_p"] == 0.9


def test_run_eval_parallel_processes_all_rows_with_bounded_workers(tmp_path) -> None:
    client = TrackingClient()

    summary = run_eval(
        task=ManyExampleTask(count=20),
        client=client,
        out_dir=str(tmp_path),
        cfg=EvalConfig(max_workers=3),
        resume=False,
        runtime_name="zero_shot",
    )

    preds = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(preds) == 20
    assert summary["run_info"]["processed"] == 20
    assert client.calls == 20
    assert client.max_active <= 3


def test_run_eval_uses_async_batch_capable_client(tmp_path) -> None:
    client = BatchClient()

    summary = run_eval(
        task=ManyExampleTask(count=20),
        client=client,
        out_dir=str(tmp_path),
        cfg=EvalConfig(max_workers=4),
        resume=False,
        runtime_name="zero_shot",
    )

    preds = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(preds) == 20
    assert summary["run_info"]["processed"] == 20
    assert client.batch_calls == 1
    assert client.single_calls == 0
    assert client.max_concurrency_seen == 4
