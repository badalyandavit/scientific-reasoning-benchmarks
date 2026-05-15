from __future__ import annotations

import json
from dataclasses import dataclass, field

from .models import BaseModelClient
from .schemas import QueryExample, RuntimeAnswer
from src.utils.text import normalize_answer_text


@dataclass(slots=True)
class ScoreResult:
    scorer_type: str
    correct: bool | None
    matched_reference: str | None
    score: float | None
    metadata: dict[str, object] = field(default_factory=dict)


def _mcq_label_match(example: QueryExample, answer: RuntimeAnswer) -> ScoreResult:
    prediction = (answer.label or answer.normalized_answer or "").strip() or None
    reference = (example.reference_answer or example.gold_label or "").strip() or None
    if prediction is None or reference is None:
        return ScoreResult(
            scorer_type="mcq_label_match",
            correct=False,
            matched_reference=reference,
            score=0.0,
        )
    return ScoreResult(
        scorer_type="mcq_label_match",
        correct=prediction.casefold() == reference.casefold(),
        matched_reference=reference,
        score=1.0 if prediction.casefold() == reference.casefold() else 0.0,
        metadata={"predicted": prediction},
    )


def _short_answer_exact_or_normalized_match(example: QueryExample, answer: RuntimeAnswer) -> ScoreResult:
    prediction = (answer.normalized_answer or answer.answer_text or "").strip() or None
    references = example.reference_answers()
    if prediction is None or not references:
        return ScoreResult(
            scorer_type="short_answer_exact_or_normalized_match",
            correct=False,
            matched_reference=references[0] if references else None,
            score=0.0,
        )

    normalized_prediction = normalize_answer_text(prediction)
    for reference in references:
        normalized_reference = normalize_answer_text(reference)
        if prediction == reference or normalized_prediction == normalized_reference:
            return ScoreResult(
                scorer_type="short_answer_exact_or_normalized_match",
                correct=True,
                matched_reference=reference,
                score=1.0,
                metadata={"normalized_prediction": normalized_prediction},
            )

    return ScoreResult(
        scorer_type="short_answer_exact_or_normalized_match",
        correct=False,
        matched_reference=references[0],
        score=0.0,
        metadata={"normalized_prediction": normalized_prediction},
    )


def _judge_model_score(
    example: QueryExample,
    answer: RuntimeAnswer,
    *,
    client: BaseModelClient | None,
    model_name: str | None,
) -> ScoreResult:
    if client is None or model_name is None:
        return ScoreResult(
            scorer_type="judge_model_score",
            correct=None,
            matched_reference=None,
            score=None,
            metadata={"judged": False, "reason": "judge client unavailable"},
        )

    prompt = (
        "Evaluate whether the candidate answer correctly answers the benchmark question.\n"
        "Output JSON only with keys: score, correct, matched_reference, explanation.\n"
        "score must be between 0 and 1.\n"
        f"Question:\n{example.rendered_query()}\n"
        f"Reference answers: {json.dumps(example.reference_answers(), ensure_ascii=True)}\n"
        f"Candidate answer: {json.dumps(answer.answer_text, ensure_ascii=True)}\n"
        f"Candidate normalized_answer: {json.dumps(answer.normalized_answer, ensure_ascii=True)}"
    )
    response = client.generate(model_name=model_name, prompt=prompt, example=example, stage="judge_model_score")
    try:
        payload = json.loads(response.text)
    except json.JSONDecodeError:
        payload = {}
    score = payload.get("score")
    try:
        parsed_score = float(score)
    except (TypeError, ValueError):
        parsed_score = None
    if parsed_score is not None:
        parsed_score = max(0.0, min(1.0, parsed_score))
    correct = payload.get("correct")
    if not isinstance(correct, bool):
        correct = None if parsed_score is None else parsed_score >= 0.5
    return ScoreResult(
        scorer_type="judge_model_score",
        correct=correct,
        matched_reference=str(payload.get("matched_reference")).strip() if payload.get("matched_reference") is not None else None,
        score=parsed_score,
        metadata={
            "judged": True,
            "explanation": str(payload.get("explanation", "")).strip(),
            "raw_text": response.text,
        },
    )


def score_runtime_answer(
    example: QueryExample,
    answer: RuntimeAnswer,
    *,
    client: BaseModelClient | None = None,
    model_name: str | None = None,
) -> ScoreResult:
    scorer_type = str(example.scorer_type or "")
    if scorer_type == "mcq_label_match":
        return _mcq_label_match(example, answer)
    if scorer_type == "short_answer_exact_or_normalized_match":
        return _short_answer_exact_or_normalized_match(example, answer)
    if scorer_type == "judge_model_score":
        return _judge_model_score(example, answer, client=client, model_name=model_name)
    raise ValueError(f"Unsupported scorer_type: {scorer_type}")
