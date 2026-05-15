from __future__ import annotations

import re

from src.utils.text import normalize_answer_text


DEFAULT_CHOICE_LABELS = ["A", "B", "C", "D"]
ANSWER_LINE_RE = re.compile(r"^(?:ANSWER\s*[:\-]?\s*)?[\(\[]?\s*([A-Z0-9])\s*[\)\]]?\s*[\.]?\s*$", re.IGNORECASE)
ANSWER_PHRASE_RE = re.compile(
    r"\b(?:(?:the\s+)?correct\s+answer|(?:final\s+)?answer)\s+(?:is\s+)?(?:option\s+)?[:\-]?\s*[\(\[]?\s*([A-Z0-9])\s*[\)\]]?",
    re.IGNORECASE,
)
ANSWER_PREFIX_RE = re.compile(
    r"^(?:final\s+)?answer\s*[:\-]\s*[\(\[]?\s*([A-Z0-9])\s*[\)\]]?(?:\s*[\.:\-].*)?$",
    re.IGNORECASE,
)


def choice_labels(size: int) -> list[str]:
    return [chr(ord("A") + idx) for idx in range(max(0, int(size)))]


def parse_choice_label(text: str, label_space: list[str] | None = None) -> str | None:
    if not text:
        return None
    labels = [str(label).strip() for label in (label_space or DEFAULT_CHOICE_LABELS) if str(label).strip()]
    if not labels:
        return None
    saw_answer_label = False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if saw_answer_label:
            matched = _match_label(line, labels)
            if matched is not None:
                return matched
            return None
        matched = _match_label(line, labels)
        if matched is not None:
            return matched
        if line.rstrip(":").strip().upper() == "ANSWER":
            saw_answer_label = True
            continue
        break
    return _match_conservative_answer_phrase(lines, labels)


def parse_default_choice_label(text: str) -> str | None:
    return parse_choice_label(text, DEFAULT_CHOICE_LABELS)


def choice_index_from_answer(
    answer: object,
    choices: list[str],
    label_space: list[str] | None = None,
) -> int | None:
    labels = label_space or choice_labels(len(choices))
    if isinstance(answer, int):
        return answer if 0 <= answer < len(choices) else None

    raw = str(answer).strip()
    if not raw:
        return None
    if raw.isdigit():
        idx = int(raw)
        if 0 <= idx < len(choices):
            return idx

    label = parse_choice_label(raw, labels)
    if label is not None and label in labels:
        idx = labels.index(label)
        if 0 <= idx < len(choices):
            return idx

    normalized_answer = normalize_answer_text(raw)
    for idx, choice in enumerate(choices):
        if normalized_answer == normalize_answer_text(choice):
            return idx
    return None


def _match_label(line: str, labels: list[str]) -> str | None:
    match = ANSWER_LINE_RE.match(line)
    if match:
        raw = match.group(1).upper()
        for label in labels:
            if raw == label.upper():
                return label
    upper = line.upper()
    for label in labels:
        normalized = label.upper()
        if upper == normalized:
            return label
        if upper.startswith(f"ANSWER: {normalized}") or upper.startswith(f"ANSWER {normalized}"):
            return label
    return None


def _match_conservative_answer_phrase(lines: list[str], labels: list[str]) -> str | None:
    matches: list[str] = []
    for line in lines:
        for pattern in (ANSWER_PREFIX_RE, ANSWER_PHRASE_RE):
            for match in pattern.finditer(line):
                raw = match.group(1).upper()
                for label in labels:
                    if raw == label.upper():
                        matches.append(label)
                        break

    unique_matches = []
    for label in matches:
        if label not in unique_matches:
            unique_matches.append(label)
    if len(unique_matches) == 1:
        return unique_matches[0]
    return None
