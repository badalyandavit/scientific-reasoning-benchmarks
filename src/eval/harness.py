from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None

from src.benchmark_support.models import OpenAIModelClient as JudgeModelClient
from src.benchmark_support.benchmark import BenchmarkExample, BenchmarkTask
from src.benchmark_support.scoring import ScoreResult, score_runtime_answer
from src.benchmarks.adapters import build_runtime_answer, to_query_example
from src.eval.config import EvalConfig
from src.eval.summary import (
    accumulate_prediction_row,
    finalize_per_subject,
    finalize_summary_state,
    new_summary_state,
)
from src.models.base_client import BaseLLMClient, ChatResult
from src.utils.io import append_jsonl, write_json


SUMMARY_SCHEMA_VERSION = 2


def _safe_chat_with_meta(
    client: BaseLLMClient,
    messages: list[dict[str, object]],
    cfg: EvalConfig,
) -> ChatResult:
    last_err: Exception | None = None
    for attempt in range(cfg.max_retries):
        try:
            stop = cfg.stop or None
            return client.chat_with_meta(
                messages,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=stop,
            )
        except Exception as exc:
            last_err = exc
            sleep_s = cfg.retry_base_seconds * (2**attempt) + random.random() * 0.25
            time.sleep(sleep_s)
    if last_err is not None:
        raise last_err
    raise RuntimeError("Unknown failure in _safe_chat_with_meta")


def _safe_batch_chat_with_meta(
    client: BaseLLMClient,
    messages_batch: list[list[dict[str, object]]],
    cfg: EvalConfig,
) -> list[ChatResult]:
    batch_chat = getattr(client, "batch_chat_with_meta", None)
    if not callable(batch_chat):
        raise RuntimeError("Client does not support batch_chat_with_meta.")
    stop = cfg.stop or None
    return batch_chat(
        messages_batch,
        max_concurrency=cfg.max_workers,
        max_retries=cfg.max_retries,
        retry_base_seconds=cfg.retry_base_seconds,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        max_tokens=cfg.max_tokens,
        stop=stop,
    )


def _load_prediction_rows(preds_path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with open(preds_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except FileNotFoundError:
        pass
    return rows


def _file_fingerprint(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    byte_count = 0
    row_count = 0
    last_byte = b""
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            byte_count += len(chunk)
            row_count += chunk.count(b"\n")
            last_byte = chunk[-1:]
            digest.update(chunk)
    if byte_count > 0 and last_byte != b"\n":
        row_count += 1
    return {
        "sha256": digest.hexdigest(),
        "bytes": byte_count,
        "rows": row_count,
    }


def _task_dataset_info(task: BenchmarkTask) -> dict[str, Any] | None:
    info: dict[str, Any] = {}
    dataset_path = getattr(task, "path", None)
    if dataset_path is not None:
        path = Path(dataset_path)
        info["path"] = str(path)
        if path.exists() and path.is_file():
            info.update(_file_fingerprint(path))

    dataset_format = getattr(task, "dataset_format", None)
    if dataset_format:
        info["format"] = str(dataset_format)

    dataset_id = getattr(task, "dataset_id", None)
    if dataset_id:
        info["dataset_id"] = str(dataset_id)
    cache_dir = getattr(task, "cache_dir", None)
    if cache_dir:
        info["cache_dir"] = str(cache_dir)

    return info or None


def _eval_cfg_summary(cfg: EvalConfig) -> dict[str, Any]:
    data = asdict(cfg)
    data.pop("split", None)
    if data.get("stop") is None:
        data.pop("stop", None)
    return data


def _runtime_config_summary(client: BaseLLMClient) -> dict[str, Any] | None:
    config: dict[str, Any] = {}
    class_name = client.__class__.__name__

    if class_name == "SelfConsistencyClient":
        config["self_consistency"] = {
            "samples": int(getattr(client, "samples")),
            "temperature": float(getattr(client, "temperature")),
            "top_p": getattr(client, "top_p"),
        }
    elif class_name == "LeastToMostClient":
        config["least_to_most"] = {
            "max_subproblems": int(getattr(client, "max_subproblems")),
            "decomposition_max_tokens": int(getattr(client, "decomposition_max_tokens")),
            "subproblem_max_tokens": int(getattr(client, "subproblem_max_tokens")),
            "final_max_tokens": int(getattr(client, "final_max_tokens")),
        }
    elif class_name == "DebateClient":
        config["debate"] = {
            "rounds": int(getattr(client, "rounds")),
            "agent_max_tokens": int(getattr(client, "agent_max_tokens")),
            "judge_max_tokens": int(getattr(client, "judge_max_tokens")),
            "agent_temperature": float(getattr(client, "agent_temperature")),
            "judge_temperature": float(getattr(client, "judge_temperature")),
        }
    elif class_name == "ReActClient":
        config["react"] = {
            "max_steps": int(getattr(client, "max_steps")),
            "max_tool_calls": getattr(client, "max_tool_calls"),
            "step_max_tokens": int(getattr(client, "step_max_tokens")),
            "max_observation_chars": getattr(client, "max_observation_chars"),
            "retrieval_enabled": getattr(client, "retrieval_tool", None) is not None,
        }
    elif class_name == "OpenAIToolClient":
        config["native_openai_tools"] = {
            "max_steps": int(getattr(client, "max_steps")),
            "max_tool_calls": getattr(client, "max_tool_calls"),
            "max_observation_chars": getattr(client, "max_observation_chars"),
            "parallel_tool_calls": bool(getattr(client, "parallel_tool_calls")),
            "retrieval_enabled": getattr(client, "retrieval_tool", None) is not None,
        }
    elif class_name == "AgentClient":
        orchestrator = getattr(client, "orchestrator", None)
        if orchestrator is not None:
            config["agent_tools"] = {
                "max_tool_calls": getattr(orchestrator, "max_tool_calls", None),
                "tools": [getattr(tool, "name", tool.__class__.__name__) for tool in getattr(orchestrator, "tools", [])],
            }
    elif class_name == "FallbackClient":
        config["fallback"] = {"enabled": True}
    elif class_name == "OpenAIClient":
        config["openai_client"] = {
            "async_batch": bool(getattr(client, "supports_async_batch", False)),
        }

    for attr in ("inner", "agent_a", "agent_b", "judge", "primary", "fallback"):
        nested = getattr(client, attr, None)
        if isinstance(nested, BaseLLMClient):
            nested_config = _runtime_config_summary(nested)
            if nested_config:
                key = f"{attr}_runtime"
                if key not in config:
                    config[key] = nested_config

    return config or None


def _runtime_metadata_summary(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(metadata, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("self_consistency", "answer_repair"):
        value = metadata.get(key)
        if value is not None:
            out[key] = value
    if isinstance(metadata.get("least_to_most"), dict):
        least = metadata["least_to_most"]
        subproblems = least.get("subproblems") if isinstance(least, dict) else None
        out["least_to_most"] = {
            "calls": least.get("calls"),
            "subproblem_count": len(subproblems) if isinstance(subproblems, list) else None,
        }
    if "debate_rounds" in metadata:
        out["debate"] = {"rounds": metadata.get("debate_rounds")}
    if "react_steps" in metadata:
        out["react"] = {
            "steps": metadata.get("react_steps"),
            "total_time_s": metadata.get("total_time_s"),
        }
    if "fallback_used" in metadata:
        out["fallback"] = {"used": metadata.get("fallback_used")}
    return out or None


def _selection_summary(
    *,
    max_per_subject: int | None,
    filter_error_types: set[str] | None,
) -> dict[str, Any] | None:
    data: dict[str, Any] = {}
    if max_per_subject is not None:
        data["max_per_subject"] = max_per_subject
    if filter_error_types:
        data["filter_error_types"] = sorted(filter_error_types)
    return data or None


def _progress_bar(total: int, desc: str):
    print(f"Starting {desc}: {total} pending examples", file=sys.stderr, flush=True)
    if tqdm is None:
        return None
    progress = tqdm(
        total=total,
        desc=desc,
        unit="ex",
        dynamic_ncols=True,
        mininterval=0.5,
        leave=True,
        file=sys.stderr,
    )
    progress.refresh()
    return progress


def _loading_bar(desc: str):
    print(f"Loading examples for {desc}...", file=sys.stderr, flush=True)
    if tqdm is None:
        return None
    progress = tqdm(
        total=None,
        desc=f"loading:{desc}",
        unit="ex",
        dynamic_ncols=True,
        mininterval=0.5,
        leave=False,
        file=sys.stderr,
    )
    progress.refresh()
    return progress


def _usage_dict(res: ChatResult) -> dict[str, int] | None:
    if res.usage is None:
        return None
    return {
        "input_tokens": int(res.usage.input_tokens or 0),
        "output_tokens": int(res.usage.output_tokens or 0),
        "total_tokens": int(res.usage.total_tokens or 0),
    }


def _predicted_index(example: BenchmarkExample, predicted_label: str | None) -> int | None:
    if not example.is_mcq or predicted_label is None:
        return None
    if predicted_label in example.label_space:
        return example.label_space.index(predicted_label)
    return None


def _is_parsed_answer(raw_answer_text: str, score_result: ScoreResult) -> bool:
    if score_result.scorer_type == "mcq_label_match":
        return bool(raw_answer_text.strip())
    return bool(raw_answer_text.strip())


def _evaluate_example(
    *,
    task: BenchmarkTask,
    client: BaseLLMClient,
    cfg: EvalConfig,
    ex: BenchmarkExample,
    judge_client: JudgeModelClient | None,
    runtime_name: str | None = None,
) -> dict[str, Any]:
    messages = task.format_messages(ex)

    t0 = time.time()
    res = _safe_chat_with_meta(client, messages, cfg)
    latency_s = time.time() - t0

    runtime_answer = build_runtime_answer(ex, res.text)
    query_example = to_query_example(ex)

    score_kwargs: dict[str, object] = {}
    if ex.scorer_type == "judge_model_score" and judge_client is not None:
        score_kwargs = {
            "client": judge_client,
            "model_name": getattr(client, "model_name", None) or res.model,
        }
    score_result = score_runtime_answer(query_example, runtime_answer, **score_kwargs)

    predicted_label = runtime_answer.label or runtime_answer.normalized_answer
    predicted_index = _predicted_index(ex, predicted_label)
    parsed = _is_parsed_answer(runtime_answer.raw_text, score_result) and not runtime_answer.abstained
    error_type = str(ex.meta.get("error_type", "") or "").strip()
    usage = _usage_dict(res)

    tool_metrics = None
    if isinstance(getattr(res, "metadata", None), dict):
        tool_metrics = res.metadata.get("tool_metrics")
    runtime_metadata = _runtime_metadata_summary(res.metadata)

    row = {
        "example_id": ex.example_id,
        "runtime": runtime_name,
        "task": task.name,
        "subject": ex.subject,
        "answer_mode": ex.answer_mode,
        "question": ex.question,
        "choices": ex.choices,
        "label_space": ex.label_space,
        "answer_idx": ex.answer_idx,
        "answer_letter": ex.answer_letter(),
        "reference_answer": ex.reference_answer,
        "reference_aliases": ex.reference_aliases,
        "scorer_type": ex.scorer_type,
        "error_type": error_type or None,
        "model": res.model or getattr(client, "model_name", None),
        "model_response": res.text,
        "predicted_answer": runtime_answer.answer_text or runtime_answer.normalized_answer,
        "pred_label": runtime_answer.label,
        "pred_idx": predicted_index,
        "parsed": parsed,
        "correct": score_result.correct,
        "score": score_result.score,
        "matched_reference": score_result.matched_reference,
        "score_metadata": score_result.metadata,
        "latency_s": latency_s,
        "usage": usage,
        "tool_metrics": tool_metrics,
    }
    if runtime_metadata is not None:
        row["runtime_metadata"] = runtime_metadata
    return row


def _row_from_result(
    *,
    task: BenchmarkTask,
    client: BaseLLMClient,
    ex: BenchmarkExample,
    res: ChatResult,
    latency_s: float,
    judge_client: JudgeModelClient | None,
    runtime_name: str | None,
) -> dict[str, Any]:
    runtime_answer = build_runtime_answer(ex, res.text)
    query_example = to_query_example(ex)

    score_kwargs: dict[str, object] = {}
    if ex.scorer_type == "judge_model_score" and judge_client is not None:
        score_kwargs = {
            "client": judge_client,
            "model_name": getattr(client, "model_name", None) or res.model,
        }
    score_result = score_runtime_answer(query_example, runtime_answer, **score_kwargs)

    predicted_label = runtime_answer.label or runtime_answer.normalized_answer
    predicted_index = _predicted_index(ex, predicted_label)
    parsed = _is_parsed_answer(runtime_answer.raw_text, score_result) and not runtime_answer.abstained
    error_type = str(ex.meta.get("error_type", "") or "").strip()
    usage = _usage_dict(res)

    tool_metrics = None
    if isinstance(getattr(res, "metadata", None), dict):
        tool_metrics = res.metadata.get("tool_metrics")
    runtime_metadata = _runtime_metadata_summary(res.metadata)

    row = {
        "example_id": ex.example_id,
        "runtime": runtime_name,
        "task": task.name,
        "subject": ex.subject,
        "answer_mode": ex.answer_mode,
        "question": ex.question,
        "choices": ex.choices,
        "label_space": ex.label_space,
        "answer_idx": ex.answer_idx,
        "answer_letter": ex.answer_letter(),
        "reference_answer": ex.reference_answer,
        "reference_aliases": ex.reference_aliases,
        "scorer_type": ex.scorer_type,
        "error_type": error_type or None,
        "model": res.model or getattr(client, "model_name", None),
        "model_response": res.text,
        "predicted_answer": runtime_answer.answer_text or runtime_answer.normalized_answer,
        "pred_label": runtime_answer.label,
        "pred_idx": predicted_index,
        "parsed": parsed,
        "correct": score_result.correct,
        "score": score_result.score,
        "matched_reference": score_result.matched_reference,
        "score_metadata": score_result.metadata,
        "latency_s": latency_s,
        "usage": usage,
        "tool_metrics": tool_metrics,
    }
    if runtime_metadata is not None:
        row["runtime_metadata"] = runtime_metadata
    return row


def _evaluate_examples_batch(
    *,
    task: BenchmarkTask,
    client: BaseLLMClient,
    cfg: EvalConfig,
    examples: list[BenchmarkExample],
    judge_client: JudgeModelClient | None,
    runtime_name: str | None = None,
) -> list[dict[str, Any]]:
    messages_batch = [task.format_messages(ex) for ex in examples]
    t0 = time.time()
    results = _safe_batch_chat_with_meta(client, messages_batch, cfg)
    elapsed = time.time() - t0
    per_example_latency = elapsed / len(examples) if examples else 0.0
    return [
        _row_from_result(
            task=task,
            client=client,
            ex=ex,
            res=res,
            latency_s=per_example_latency,
            judge_client=judge_client,
            runtime_name=runtime_name,
        )
        for ex, res in zip(examples, results, strict=True)
    ]


def run_eval(
    task: BenchmarkTask,
    client: BaseLLMClient,
    out_dir: str,
    cfg: EvalConfig,
    max_per_subject: int | None = None,
    filter_error_types: set[str] | None = None,
    resume: bool = True,
    runtime_name: str | None = None,
    detailed_summary: bool = False,
) -> dict[str, Any]:
    preds_path = f"{out_dir}/predictions.jsonl"
    summary_path = f"{out_dir}/summary.json"

    if not resume:
        preds_file = Path(preds_path)
        if preds_file.exists():
            preds_file.unlink()

    existing_rows = _load_prediction_rows(preds_path) if resume else []
    done_ids = {
        str(row.get("example_id"))
        for row in existing_rows
        if isinstance(row.get("example_id"), str)
    }

    global_state = new_summary_state()
    per_subject_state: dict[str, dict[str, Any]] = {}
    for row in existing_rows:
        accumulate_prediction_row(row, global_state=global_state, per_subject_state=per_subject_state)

    progress_desc = f"{runtime_name}:{task.name}:{cfg.split}" if runtime_name else f"{task.name}:{cfg.split}"
    loading = _loading_bar(progress_desc)
    pending_examples: list[BenchmarkExample] = []
    try:
        for ex in task.iter_examples(cfg.split, max_per_subject=max_per_subject, filter_error_types=filter_error_types):
            if ex.example_id not in done_ids:
                pending_examples.append(ex)
            if loading is not None:
                loading.update(1)
    finally:
        if loading is not None:
            loading.close()

    rows_to_write: list[dict[str, Any]] = []
    interrupted = False
    processed = 0
    models_seen = {
        str(row.get("model")).strip()
        for row in existing_rows
        if isinstance(row.get("model"), str) and str(row.get("model")).strip()
    }
    judge_client: JudgeModelClient | None = None
    if any(ex.scorer_type == "judge_model_score" for ex in pending_examples):
        judge_client = JudgeModelClient()

    progress = _progress_bar(len(pending_examples), desc=progress_desc)
    try:
        if cfg.max_workers <= 1:
            for ex in pending_examples:
                row = _evaluate_example(
                    task=task,
                    client=client,
                    cfg=cfg,
                    ex=ex,
                    judge_client=judge_client,
                    runtime_name=runtime_name,
                )
                accumulate_prediction_row(row, global_state=global_state, per_subject_state=per_subject_state)
                rows_to_write.append(row)
                if isinstance(row.get("model"), str) and str(row.get("model")).strip():
                    models_seen.add(str(row["model"]).strip())
                if progress is not None:
                    progress.update(1)
                processed += 1
        elif bool(getattr(client, "supports_async_batch", False)) and callable(getattr(client, "batch_chat_with_meta", None)):
            rows = _evaluate_examples_batch(
                task=task,
                client=client,
                cfg=cfg,
                examples=pending_examples,
                judge_client=judge_client,
                runtime_name=runtime_name,
            )
            for row in rows:
                accumulate_prediction_row(row, global_state=global_state, per_subject_state=per_subject_state)
                rows_to_write.append(row)
                if isinstance(row.get("model"), str) and str(row.get("model")).strip():
                    models_seen.add(str(row["model"]).strip())
                processed += 1
            if progress is not None:
                progress.update(len(rows))
        else:
            parallel_interrupted = False
            futures: dict[Future[dict[str, Any]], str] = {}
            executor = ThreadPoolExecutor(max_workers=cfg.max_workers)
            try:
                futures = {
                    executor.submit(
                        _evaluate_example,
                        task=task,
                        client=client,
                        cfg=cfg,
                        ex=ex,
                        judge_client=judge_client,
                        runtime_name=runtime_name,
                    ): ex.example_id
                    for ex in pending_examples
                }
                for future in as_completed(futures):
                    row = future.result()
                    accumulate_prediction_row(row, global_state=global_state, per_subject_state=per_subject_state)
                    rows_to_write.append(row)
                    if isinstance(row.get("model"), str) and str(row.get("model")).strip():
                        models_seen.add(str(row["model"]).strip())
                    if progress is not None:
                        progress.update(1)
                    processed += 1
            except KeyboardInterrupt:
                parallel_interrupted = True
                for future in futures:
                    future.cancel()
                raise
            finally:
                executor.shutdown(wait=not parallel_interrupted, cancel_futures=parallel_interrupted)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if progress is not None:
            progress.close()

    if rows_to_write:
        append_jsonl(preds_path, rows_to_write)

    run_info: dict[str, Any] = {
        "task": task.name,
        "runtime": runtime_name,
        "split": cfg.split,
        "eval_cfg": _eval_cfg_summary(cfg),
        "resume": resume,
        "existing_predictions": len(existing_rows),
        "processed": processed,
        "processed_total": len(existing_rows) + processed,
        "interrupted": interrupted,
        "models": sorted(models_seen),
    }
    runtime_config = _runtime_config_summary(client)
    if runtime_config is not None:
        run_info["runtime_config"] = runtime_config
    dataset_info = _task_dataset_info(task)
    if dataset_info is not None:
        run_info["dataset"] = dataset_info
    selection_info = _selection_summary(max_per_subject=max_per_subject, filter_error_types=filter_error_types)
    if selection_info is not None:
        run_info["selection"] = selection_info

    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "summary_format": "detailed" if detailed_summary else "compact",
        "run_info": run_info,
        "global": finalize_summary_state(global_state, detailed=detailed_summary),
        "per_subject": finalize_per_subject(per_subject_state, detailed=detailed_summary),
    }

    write_json(summary_path, summary)
    return summary
