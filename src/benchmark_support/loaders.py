from __future__ import annotations

import json
import re
from pathlib import Path

from src.utils.text import normalize_text

from .schemas import BenchmarkChoice, BenchmarkMedia, QueryExample


def _merged_metadata(obj: dict[str, object]) -> dict[str, object]:
    metadata = dict(obj.get("metadata", {})) if isinstance(obj.get("metadata"), dict) else {}
    for key in (
        "error_type",
        "source",
        "correct_answer",
        "potential_reason",
        "answer_type",
        "category",
        "split",
    ):
        if key in obj and key not in metadata:
            metadata[key] = obj[key]
    return metadata


def _parse_native_example(obj: dict[str, object], fallback_id: str, *, default_reasoning_profile: str) -> QueryExample:
    query = str(obj.get("query", obj.get("prompt_text", obj.get("prompt", obj.get("question", ""))))).strip()
    if not query:
        raise ValueError("Native example requires query/prompt_text/prompt.")

    raw_label_space = obj.get("label_space", [])
    label_space = [str(x).strip() for x in raw_label_space] if isinstance(raw_label_space, list) else []
    choices = [
        BenchmarkChoice(
            key=str(item.get("key", item.get("label", ""))).strip(),
            text=str(item.get("text", item.get("value", ""))).strip(),
        )
        for item in list(obj.get("choices", []))
        if isinstance(item, dict)
    ]
    if not choices and label_space:
        choices = [BenchmarkChoice(key=label, text="") for label in label_space if label]

    answer_mode = str(obj.get("answer_mode", "mcq" if choices or label_space else "short_answer")).strip().lower()
    if answer_mode not in {"mcq", "short_answer"}:
        raise ValueError(f"Unsupported native answer_mode: {answer_mode}")

    media = _extract_media_items(obj)
    reference_answer = _optional_clean_text(obj.get("reference_answer", obj.get("gold_label", obj.get("answer"))))
    reference_aliases = _string_list(obj.get("reference_aliases"))
    scorer_type = _optional_clean_text(obj.get("scorer_type"))
    subject = _optional_clean_text(obj.get("subject"))
    metadata = _merged_metadata(obj)

    return QueryExample(
        example_id=str(obj.get("id", obj.get("example_id", fallback_id))),
        query=query,
        label_space=label_space,
        gold_label=_optional_clean_text(obj.get("gold_label")),
        support_facts=_string_list(obj.get("support_facts")),
        answer_mode=answer_mode,
        choices=choices,
        media=media,
        subject=subject,
        reference_answer=reference_answer,
        reference_aliases=reference_aliases,
        scorer_type=scorer_type,
        scorer_config=dict(obj.get("scorer_config", {})) if isinstance(obj.get("scorer_config"), dict) else {},
        metadata=metadata,
        reasoning_profile=str(obj.get("reasoning_profile", default_reasoning_profile)).strip() or default_reasoning_profile,
    )


def _extract_media_items(obj: dict[str, object]) -> list[BenchmarkMedia]:
    raw_items = obj.get("media")
    if raw_items is None:
        raw_items = obj.get("images")
    if raw_items is None:
        raw_items = obj.get("image", [])
    if not isinstance(raw_items, list):
        raw_items = [raw_items] if raw_items else []
    media: list[BenchmarkMedia] = []
    for item in raw_items:
        if isinstance(item, BenchmarkMedia):
            media.append(item)
            continue
        if isinstance(item, str):
            value = item.strip()
            if not value:
                continue
            if value.startswith("http://") or value.startswith("https://") or value.startswith("data:"):
                media.append(BenchmarkMedia(url=value))
            else:
                media.append(BenchmarkMedia(path=value))
            continue
        if isinstance(item, dict):
            media.append(
                BenchmarkMedia(
                    kind=str(item.get("kind", "image")).strip() or "image",
                    url=_optional_clean_text(item.get("url")),
                    path=_optional_clean_text(item.get("path")),
                    caption=_optional_clean_text(item.get("caption")) or "",
                    mime_type=_optional_clean_text(item.get("mime_type")),
                    metadata=dict(item.get("metadata", {})) if isinstance(item.get("metadata"), dict) else {},
                )
            )
    return media


def _optional_clean_text(value: object | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _string_list(value: object | None) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _extract_choice_container(obj: dict[str, object]) -> object:
    for key in ("choices", "options"):
        if key in obj:
            return obj[key]

    letter_choices = {k: obj[k] for k in obj if len(k) == 1 and k.upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    if letter_choices:
        return {k.upper(): v for k, v in letter_choices.items()}
    raise ValueError("Could not find choices/options fields for MMLU-style row.")


def _extract_choices(choice_container: object) -> tuple[list[str], list[str]]:
    if isinstance(choice_container, list):
        if all(isinstance(item, str) for item in choice_container):
            option_texts = [item.strip() for item in choice_container if item.strip()]
            option_keys = [str(idx) for idx in range(len(option_texts))]
            return option_texts, option_keys

        if all(isinstance(item, dict) for item in choice_container):
            option_texts: list[str] = []
            option_keys: list[str] = []
            for idx, item in enumerate(choice_container):
                raw_text = item.get("text", item.get("value", item.get("choice", "")))
                text = str(raw_text).strip()
                if not text:
                    continue
                option_texts.append(text)
                option_keys.append(str(item.get("label", item.get("option", idx))))
            return option_texts, option_keys

    if isinstance(choice_container, dict):
        sorted_items = sorted(choice_container.items(), key=lambda kv: (0, int(str(kv[0]))) if str(kv[0]).isdigit() else (1, str(kv[0]).upper()))
        option_texts = [str(v).strip() for _, v in sorted_items if str(v).strip()]
        option_keys = [str(k).strip() for k, v in sorted_items if str(v).strip()]
        return option_texts, option_keys

    raise ValueError("Unsupported choices/options format. Expected list or dict.")


def _extract_answer_index(answer: object, option_texts: list[str], option_keys: list[str]) -> int:
    num_options = len(option_texts)
    if num_options == 0:
        raise ValueError("No options found.")

    if isinstance(answer, int):
        if 0 <= answer < num_options:
            return answer
        raise ValueError(f"Answer index {answer} is out of range for {num_options} options.")

    raw = str(answer).strip()
    if not raw:
        raise ValueError("Answer field is empty.")

    if raw.isdigit():
        idx = int(raw)
        if 0 <= idx < num_options:
            return idx

    upper = raw.upper()
    letter_idx = ord(upper[0]) - ord("A") if upper and upper[0].isalpha() else -1
    if 0 <= letter_idx < num_options:
        return letter_idx

    for idx, key in enumerate(option_keys):
        if upper == key.upper():
            return idx

    normalized = normalize_text(raw)
    for idx, text in enumerate(option_texts):
        if normalized == normalize_text(text):
            return idx

    raise ValueError(f"Could not map answer={answer!r} onto available options.")


def _split_choices_from_question_text(question: str) -> tuple[str, list[str]]:
    text = question.strip()
    if not text:
        return "", []
    lines = [line.rstrip() for line in text.splitlines()]
    option_blocks: list[list[str]] = []
    stem_lines: list[str] = []
    capture = False
    current_block: list[str] = []
    for line in lines:
        stripped = line.rstrip()
        if stripped.lower().startswith("answer choices:"):
            capture = True
            continue
        if not capture:
            stem_lines.append(line)
            continue
        if capture:
            if re.match(r"^[A-Z]\.\s+", stripped.strip()):
                if current_block:
                    option_blocks.append(current_block)
                current_block = [stripped.strip()]
                continue
            if current_block:
                current_block.append(stripped)
    if current_block:
        option_blocks.append(current_block)
    if not option_blocks:
        return text, []
    options: list[str] = []
    for block in option_blocks:
        head = block[0].strip()
        match = re.match(r"^([A-Z])\.\s+(.*)$", head)
        if match is None:
            return text, []
        parts = [match.group(2).strip()]
        for continuation in block[1:]:
            cleaned = continuation.strip()
            if cleaned:
                parts.append(cleaned)
        options.append("\n".join(parts).strip())
    stem = "\n".join(stem_lines).strip()
    return stem or text, options


def _extract_choices_from_question_text(question: str) -> list[str]:
    return _split_choices_from_question_text(question)[1]


def _parse_mmlu_example(obj: dict[str, object], fallback_id: str, *, default_reasoning_profile: str) -> QueryExample:
    question = str(obj.get("question", obj.get("query", obj.get("prompt", "")))).strip()
    if not question:
        raise ValueError("Missing question/query/prompt for MMLU-style row.")

    choice_container = _extract_choice_container(obj)
    option_texts, option_keys = _extract_choices(choice_container)
    if not option_texts:
        raise ValueError("MMLU-style row has no valid option text.")

    answer = obj.get(
        "answer",
        obj.get(
            "target",
            obj.get(
                "gold_label",
                obj.get(
                    "label",
                    obj.get(
                        "answer_idx",
                        obj.get("answer_index", obj.get("answer_key", obj.get("answerKey", obj.get("correct_answer", obj.get("correct"))))),
                    ),
                ),
            ),
        ),
    )
    if answer is None:
        raise ValueError("MMLU-style row missing answer field.")

    answer_index = _extract_answer_index(answer, option_texts, option_keys)
    label_space = [chr(ord("A") + idx) for idx in range(len(option_texts))]
    gold_label = label_space[answer_index]
    choices = [BenchmarkChoice(key=label, text=text) for label, text in zip(label_space, option_texts, strict=True)]
    options_block = "\n".join(choice.rendered() for choice in choices)
    query = f"{question}\n\nOptions:\n{options_block}"
    metadata = _merged_metadata(obj)
    subject = _optional_clean_text(obj.get("subject", obj.get("category")))

    return QueryExample(
        example_id=str(obj.get("id", obj.get("example_id", fallback_id))),
        query=query,
        label_space=label_space,
        gold_label=gold_label,
        support_facts=_string_list(obj.get("support_facts")),
        answer_mode="mcq",
        choices=choices,
        subject=subject,
        reference_answer=gold_label,
        scorer_type="mcq_label_match",
        metadata=metadata,
        reasoning_profile=default_reasoning_profile,
    )


def _parse_hle_example(obj: dict[str, object], fallback_id: str) -> QueryExample:
    question = _optional_clean_text(obj.get("question", obj.get("query", obj.get("prompt"))))
    if question is None:
        raise ValueError("HLE-style row requires question/query/prompt.")

    media = _extract_media_items(obj)
    subject = _optional_clean_text(obj.get("subject", obj.get("category")))
    metadata = _merged_metadata(obj)

    try:
        choice_container = _extract_choice_container(obj)
    except ValueError:
        choice_container = None

    answer_type = _optional_clean_text(obj.get("answer_type"))
    normalized_answer_type = re.sub(r"[\s_-]+", "", (answer_type or "").casefold())
    if choice_container is None and normalized_answer_type in {"multiplechoice", "mcq"}:
        question_without_choices, inferred_options = _split_choices_from_question_text(question)
        if inferred_options:
            choice_container = inferred_options
            question = question_without_choices

    if choice_container is not None:
        option_texts, _ = _extract_choices(choice_container)
        label_space = [chr(ord("A") + idx) for idx in range(len(option_texts))]
        choices = [BenchmarkChoice(key=label, text=text) for label, text in zip(label_space, option_texts, strict=True)]
        answer = obj.get("answer", obj.get("reference_answer", obj.get("gold_label")))
        if answer is None:
            raise ValueError("HLE multiple-choice row missing answer/reference_answer.")
        answer_index = _extract_answer_index(answer, option_texts, label_space)
        gold_label = label_space[answer_index]
        return QueryExample(
            example_id=str(obj.get("id", obj.get("example_id", fallback_id))),
            query=question,
            label_space=label_space,
            gold_label=gold_label,
            answer_mode="mcq",
            choices=choices,
            media=media,
            subject=subject,
            reference_answer=gold_label,
            reference_aliases=_string_list(obj.get("reference_aliases")),
            scorer_type=str(obj.get("scorer_type", "mcq_label_match")),
            scorer_config=dict(obj.get("scorer_config", {})) if isinstance(obj.get("scorer_config"), dict) else {},
            metadata=metadata,
            reasoning_profile=str(obj.get("reasoning_profile", "hle")).strip() or "hle",
        )

    reference_answer = _optional_clean_text(obj.get("answer", obj.get("reference_answer", obj.get("gold_label"))))
    if reference_answer is None:
        raise ValueError("HLE short-answer row missing answer/reference_answer.")

    return QueryExample(
        example_id=str(obj.get("id", obj.get("example_id", fallback_id))),
        query=question,
        label_space=[],
        gold_label=reference_answer,
        answer_mode="short_answer",
        choices=[],
        media=media,
        subject=subject,
        reference_answer=reference_answer,
        reference_aliases=_string_list(obj.get("reference_aliases", obj.get("aliases"))),
        scorer_type=str(obj.get("scorer_type", "short_answer_exact_or_normalized_match")),
        scorer_config=dict(obj.get("scorer_config", {})) if isinstance(obj.get("scorer_config"), dict) else {},
        metadata=metadata,
        reasoning_profile=str(obj.get("reasoning_profile", "hle")).strip() or "hle",
    )


def load_jsonl_examples(
    path: str | Path,
    dataset_format: str | None = None,
    *,
    default_reasoning_profile: str = "legacy_mmlu",
) -> list[QueryExample]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}. "
            "Set `dataset_path` to your dataset JSONL location or create that file."
        )

    mode = (dataset_format or "auto").strip().lower()
    examples: list[QueryExample] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        lines = enumerate(handle, start=1)
        for line_no, row in lines:
            if not row.strip():
                continue
            try:
                obj = json.loads(row)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row {line_no} in {dataset_path}: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Dataset row {line_no} is not a JSON object.")

            fallback_id = f"row_{line_no}"
            if mode in {"native", "baseline"}:
                examples.append(_parse_native_example(obj, fallback_id, default_reasoning_profile=default_reasoning_profile))
                continue

            if mode in {"mmlu", "mmlu_redux", "multiple_choice"}:
                examples.append(_parse_mmlu_example(obj, fallback_id, default_reasoning_profile=default_reasoning_profile))
                continue

            if mode in {"hle", "humanitys_last_exam"}:
                examples.append(_parse_hle_example(obj, fallback_id))
                continue

            for parser in (
                lambda raw, fid: _parse_native_example(raw, fid, default_reasoning_profile=default_reasoning_profile),
                lambda raw, fid: _parse_hle_example(raw, fid),
                lambda raw, fid: _parse_mmlu_example(raw, fid, default_reasoning_profile=default_reasoning_profile),
            ):
                try:
                    examples.append(parser(obj, fallback_id))
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"Dataset row {line_no} did not match any supported format.")
    return examples
