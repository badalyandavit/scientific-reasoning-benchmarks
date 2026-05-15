from __future__ import annotations

import json
import re
from typing import Any

from src.benchmark_support.benchmark import BenchmarkExample
from src.benchmark_support.choices import parse_choice_label
from src.benchmark_support.schemas import (
    BenchmarkChoice,
    BenchmarkMedia,
    QueryExample,
    RuntimeAnswer,
)
from src.utils.text import normalize_answer_text


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def from_query_example(example: QueryExample) -> BenchmarkExample:
    choices = [choice.text or choice.key for choice in example.choices]
    answer_idx = None
    if example.answer_mode == "mcq" and example.gold_label in example.label_space:
        answer_idx = example.label_space.index(str(example.gold_label))
    return BenchmarkExample(
        example_id=example.example_id,
        subject=example.subject or "default",
        question=example.query,
        choices=choices,
        answer_idx=answer_idx,
        meta=dict(example.metadata or {}),
        answer_mode=example.answer_mode,
        label_space=list(example.label_space),
        gold_label=example.gold_label,
        reference_answer=example.reference_answer,
        reference_aliases=list(example.reference_aliases),
        support_facts=list(example.support_facts),
        scorer_type=str(example.scorer_type) if example.scorer_type is not None else None,
        scorer_config=dict(example.scorer_config or {}),
        media=[
            BenchmarkMedia(
                kind=media.kind,
                url=media.url,
                path=media.path,
                caption=media.caption,
                mime_type=media.mime_type,
                metadata=dict(media.metadata or {}),
            )
            for media in example.media
        ],
        reasoning_profile=str(example.reasoning_profile),
    )


def to_query_example(example: BenchmarkExample) -> QueryExample:
    return QueryExample(
        example_id=example.example_id,
        query=example.rendered_query(),
        label_space=list(example.label_space),
        gold_label=example.gold_label,
        support_facts=list(example.support_facts),
        answer_mode=example.answer_mode,
        choices=[
            BenchmarkChoice(key=label, text=choice)
            for label, choice in zip(example.label_space, example.choices, strict=False)
        ],
        media=[
            BenchmarkMedia(
                kind=media.kind,
                url=media.url,
                path=media.path,
                caption=media.caption,
                mime_type=media.mime_type,
                metadata=dict(media.metadata or {}),
            )
            for media in example.media
        ],
        subject=example.subject,
        reference_answer=example.reference_answer,
        reference_aliases=list(example.reference_aliases),
        scorer_type=example.scorer_type,
        scorer_config=dict(example.scorer_config or {}),
        metadata=dict(example.meta or {}),
        reasoning_profile=example.reasoning_profile,
    )


def build_runtime_answer(example: BenchmarkExample, raw_text: str) -> RuntimeAnswer:
    payload = _extract_json_payload(raw_text)
    if payload:
        return _runtime_answer_from_payload(example, raw_text, payload)
    return _runtime_answer_from_plain_text(example, raw_text)


def _extract_json_payload(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJECT_RE.search(stripped)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _runtime_answer_from_payload(example: BenchmarkExample, raw_text: str, payload: dict[str, Any]) -> RuntimeAnswer:
    if example.is_mcq:
        label = parse_choice_label(
            str(payload.get("label", payload.get("normalized_answer", payload.get("answer_text", "")))),
            example.label_space,
        )
        answer_text = str(payload.get("answer_text", label or "")).strip() or None
        normalized_answer = str(payload.get("normalized_answer", label or answer_text or "")).strip() or None
        abstained = bool(payload.get("abstained", label is None))
    else:
        answer_text = str(payload.get("answer_text", payload.get("normalized_answer", ""))).strip() or None
        normalized_answer = str(payload.get("normalized_answer", answer_text or "")).strip() or None
        label = None
        abstained = bool(payload.get("abstained", not answer_text))

    claims = payload.get("claims", [])
    if not isinstance(claims, list):
        claims = []
    evidence_refs = payload.get("evidence_refs", [])
    if not isinstance(evidence_refs, list):
        evidence_refs = []

    return RuntimeAnswer(
        answer_text=answer_text,
        normalized_answer=normalized_answer,
        label=label,
        confidence=_coerce_score(payload.get("confidence")),
        claims=[str(claim).strip() for claim in claims if str(claim).strip()],
        explanation=str(payload.get("explanation", "")).strip(),
        abstained=abstained,
        evidence_refs=[str(ref).strip() for ref in evidence_refs if str(ref).strip()],
        raw_text=raw_text,
        metadata={"parsed_from": "json"},
    )


def _runtime_answer_from_plain_text(example: BenchmarkExample, raw_text: str) -> RuntimeAnswer:
    text = raw_text.strip()
    if example.is_mcq:
        label = parse_choice_label(text, example.label_space)
        if label is None:
            normalized_text = normalize_answer_text(text)
            for choice_label, choice_text in zip(example.label_space, example.choices, strict=False):
                if normalized_text == normalize_answer_text(choice_text):
                    label = choice_label
                    break
        return RuntimeAnswer(
            answer_text=label,
            normalized_answer=label,
            label=label,
            confidence=1.0 if label is not None else 0.0,
            explanation="",
            abstained=label is None,
            raw_text=raw_text,
            metadata={"parsed_from": "plain_text"},
        )
    answer_text = text or None
    return RuntimeAnswer(
        answer_text=answer_text,
        normalized_answer=answer_text,
        label=None,
        confidence=1.0 if answer_text else 0.0,
        explanation="",
        abstained=answer_text is None,
        raw_text=raw_text,
        metadata={"parsed_from": "plain_text"},
    )


def _coerce_score(value: object, default: float = 0.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(0.0, min(1.0, score))
