from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from src.models.base_client import BaseLLMClient
from src.models.client_factory import add_model_client_args, build_llm_client
from src.utils.io import append_jsonl, write_json

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    match = _JSON_RE.search(text)
    if not match:
        return None
    blob = match.group(0)
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None


def _progress(iterable, desc: str):
    if tqdm is None:
        return iterable
    return tqdm(iterable, desc=desc, unit="ex")


def _safe_chat(client: BaseLLMClient, messages: list[dict[str, object]], max_retries: int = 3, **kwargs: Any) -> str:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return client.chat(messages, **kwargs)
        except Exception as exc:
            last_err = exc
            time.sleep((2**attempt) + random.random() * 0.25)
    raise last_err if last_err is not None else RuntimeError("Unknown failure in _safe_chat")


def _load_predictions(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _build_prompt(row: dict[str, Any]) -> list[dict[str, object]]:
    predicted_value = row.get("pred_label", row.get("predicted_answer", row.get("pred_letter", "")))
    reference_value = row.get("answer_letter", row.get("reference_answer", ""))
    taxonomy = (
        "incorrect_retrieval, hallucination, tool_misuse, context_or_memory_mistake, "
        "logic_failure, insufficient_context"
    )
    system = (
        "You are an error analysis classifier. "
        "Given the example and model output, assign one or more labels from the taxonomy. "
        "If there is not enough evidence, use insufficient_context. "
        "Return JSON only."
    )
    user = (
        f"Taxonomy: {taxonomy}\n\n"
        f"Question:\n{row.get('question','')}\n\n"
        f"Choices:\n{row.get('choices','')}\n\n"
        f"Answer (gold): {reference_value}\n"
        f"Model response:\n{row.get('model_response','')}\n\n"
        f"Parsed prediction: {predicted_value}\n"
        f"Correct: {row.get('correct')}\n"
        f"Tool metrics: {row.get('tool_metrics')}\n\n"
        "Return JSON with keys: labels (list), primary_label (string), "
        "confidence (0-1), rationale (string)."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", type=str, required=True)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--model", type=str, default=None)
    add_model_client_args(p)
    p.add_argument("--include_correct", action="store_true")
    p.add_argument("--max_examples", type=int, default=None)
    p.add_argument("--max_tokens", type=int, default=250)
    p.add_argument("--temperature", type=float, default=0.0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    preds_path = Path(args.predictions)
    if not preds_path.exists():
        raise FileNotFoundError(f"predictions file not found: {preds_path}")

    out_dir = Path(args.out_dir) if args.out_dir else preds_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "error_analysis.jsonl"
    out_summary = out_dir / "error_analysis_summary.json"

    rows = _load_predictions(preds_path)
    if not args.include_correct:
        rows = [r for r in rows if not r.get("correct", False)]
    if args.max_examples is not None:
        rows = rows[: args.max_examples]

    client = build_llm_client(
        model_name=args.model,
        provider=args.model_provider,
        openai_api_key=args.openai_api_key,
        openai_base_url=args.openai_base_url,
        openai_timeout_s=args.openai_timeout_s,
        hf_backend=args.hf_backend,
        hf_provider=args.hf_provider,
        hf_token=args.hf_token,
        hf_base_url=args.hf_base_url,
        hf_timeout_s=args.hf_timeout_s,
        hf_device=args.hf_device,
        hf_device_map=args.hf_device_map,
        hf_dtype=args.hf_dtype,
        hf_trust_remote_code=args.hf_trust_remote_code,
    )

    label_counts: dict[str, int] = {}
    primary_counts: dict[str, int] = {}
    output_rows = []

    for row in _progress(rows, desc="error_analysis"):
        predicted_value = row.get("pred_label", row.get("predicted_answer", row.get("pred_letter", "")))
        reference_value = row.get("answer_letter", row.get("reference_answer", ""))
        messages = _build_prompt(row)
        raw = _safe_chat(
            client,
            messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        parsed = _extract_json(raw) or {}
        labels = parsed.get("labels") if isinstance(parsed.get("labels"), list) else []
        primary = parsed.get("primary_label") if isinstance(parsed.get("primary_label"), str) else None
        confidence = parsed.get("confidence")
        rationale = parsed.get("rationale")

        for lab in labels:
            if isinstance(lab, str):
                label_counts[lab] = label_counts.get(lab, 0) + 1
        if primary:
            primary_counts[primary] = primary_counts.get(primary, 0) + 1

        output_rows.append(
            {
                "example_id": row.get("example_id"),
                "subject": row.get("subject"),
                "question": row.get("question"),
                "answer_value": reference_value,
                "predicted_value": predicted_value,
                "correct": row.get("correct"),
                "tool_metrics": row.get("tool_metrics"),
                "labels": labels,
                "primary_label": primary,
                "confidence": confidence,
                "rationale": rationale,
                "raw_response": raw,
            }
        )
        if len(output_rows) >= 25:
            append_jsonl(out_jsonl, output_rows)
            output_rows = []

    if output_rows:
        append_jsonl(out_jsonl, output_rows)

    total = len(rows)
    summary = {
        "predictions": str(preds_path),
        "rows": total,
        "label_counts": label_counts,
        "primary_counts": primary_counts,
        "label_rates": {k: (v / total if total else 0.0) for k, v in label_counts.items()},
        "primary_rates": {k: (v / total if total else 0.0) for k, v in primary_counts.items()},
    }
    write_json(out_summary, summary)
    print(f"Wrote {out_jsonl}")
    print(f"Wrote {out_summary}")


if __name__ == "__main__":
    main()
