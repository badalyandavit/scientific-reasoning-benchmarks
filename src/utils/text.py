from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_answer_text(text: str) -> str:
    normalized = normalize_text(str(text).replace("%", " percent"))
    normalized = normalized.replace(" percent", "%")
    return normalized.strip()


def sanitize_transport_text(text: str) -> str:
    sanitized = str(text).encode("utf-8", "replace").decode("utf-8")
    sanitized = re.sub(r"[\ud800-\udfff]", " ", sanitized)
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", sanitized)
    return sanitized
