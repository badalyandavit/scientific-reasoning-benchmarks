from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .schemas import AnswerMode, BenchmarkMedia


def _default_label_space(size: int) -> list[str]:
    return [chr(ord("A") + idx) for idx in range(size)]


def _clean_text(value: object | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


@dataclass(slots=True)
class BenchmarkExample:
    example_id: str
    subject: str
    question: str
    choices: list[str] = field(default_factory=list)
    answer_idx: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    answer_mode: AnswerMode = "mcq"
    label_space: list[str] = field(default_factory=list)
    gold_label: str | None = None
    reference_answer: str | None = None
    reference_aliases: list[str] = field(default_factory=list)
    support_facts: list[str] = field(default_factory=list)
    scorer_type: str | None = None
    scorer_config: dict[str, object] = field(default_factory=dict)
    media: list[BenchmarkMedia] = field(default_factory=list)
    reasoning_profile: str = "general"

    def __post_init__(self) -> None:
        self.subject = _clean_text(self.subject) or "default"
        self.question = str(self.question).strip()
        self.choices = [str(choice).strip() for choice in self.choices if str(choice).strip()]
        self.label_space = [str(label).strip() for label in self.label_space if str(label).strip()]
        self.reference_aliases = [str(alias).strip() for alias in self.reference_aliases if str(alias).strip()]
        self.support_facts = [str(fact).strip() for fact in self.support_facts if str(fact).strip()]
        self.meta = dict(self.meta or {})
        self.scorer_config = dict(self.scorer_config or {})

        if self.answer_mode == "mcq":
            if not self.label_space and self.choices:
                self.label_space = _default_label_space(len(self.choices))
            if self.answer_idx is not None and 0 <= self.answer_idx < len(self.label_space):
                self.gold_label = self.gold_label or self.label_space[self.answer_idx]
            self.reference_answer = self.reference_answer or self.gold_label
            self.scorer_type = self.scorer_type or "mcq_label_match"
        else:
            self.answer_idx = None
            self.label_space = []
            self.reference_answer = self.reference_answer or self.gold_label
            self.gold_label = self.reference_answer or self.gold_label
            self.scorer_type = self.scorer_type or "short_answer_exact_or_normalized_match"

    @property
    def is_mcq(self) -> bool:
        return self.answer_mode == "mcq"

    def rendered_query(self) -> str:
        if not self.is_mcq or not self.choices:
            return self.question
        has_option_block = "Options:" in self.question or any(
            f"{label}. {choice}" in self.question
            for label, choice in zip(self.label_space, self.choices, strict=False)
        )
        if has_option_block:
            return self.question
        options_block = "\n".join(
            f"{label}. {choice}"
            for label, choice in zip(self.label_space, self.choices, strict=True)
        )
        return f"{self.question}\n\nOptions:\n{options_block}"

    def answer_letter(self) -> str | None:
        if not self.is_mcq:
            return None
        if self.gold_label is not None:
            return self.gold_label
        if self.answer_idx is None or self.answer_idx < 0 or self.answer_idx >= len(self.label_space):
            return None
        return self.label_space[self.answer_idx]

    def reference_answers(self) -> list[str]:
        values: list[str] = []
        if self.reference_answer is not None and self.reference_answer.strip():
            values.append(self.reference_answer.strip())
        values.extend(alias for alias in self.reference_aliases if alias)
        return values

    def prompt_content(self) -> str | list[dict[str, object]]:
        prompt_text = self.rendered_query()
        if not self.media:
            return prompt_text

        content: list[dict[str, object]] = [{"type": "text", "text": prompt_text}]
        for index, media in enumerate(self.media, start=1):
            if media.kind != "image":
                continue
            image_url = media.url or self._media_data_url(media.path, media.mime_type)
            if not image_url:
                continue
            content.append({"type": "image_url", "image_url": {"url": image_url}})
            if media.caption.strip():
                content.append({"type": "text", "text": f"Attached image {index} caption: {media.caption.strip()}"})
        return content if len(content) > 1 else prompt_text

    @staticmethod
    def _media_data_url(path: str | None, mime_type: str | None) -> str | None:
        if not path:
            return None
        media_path = Path(path)
        if not media_path.exists() or not media_path.is_file():
            return None
        guessed_type = mime_type or mimetypes.guess_type(media_path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(media_path.read_bytes()).decode("ascii")
        return f"data:{guessed_type};base64,{encoded}"


def build_mcq_system_prompt(label_space: list[str]) -> str:
    labels = ", ".join(label_space) if label_space else "the provided labels"
    return (
        "You are taking a multiple-choice exam. "
        f"After the prompt's 'Answer:' label, respond with a single option label from: {labels}. "
        "Output only the label."
    )


def build_short_answer_system_prompt() -> str:
    return (
        "You are solving a closed-ended benchmark problem. "
        "Respond with only the final short answer and no explanation."
    )


class BenchmarkTask:
    name: str

    def iter_examples(
        self,
        split: str,
        max_per_subject: int | None = None,
        filter_error_types: set[str] | None = None,
    ) -> Iterable[BenchmarkExample]:
        raise NotImplementedError

    def format_messages(self, ex: BenchmarkExample) -> list[dict[str, object]]:
        system_prompt = (
            build_mcq_system_prompt(ex.label_space)
            if ex.is_mcq
            else build_short_answer_system_prompt()
        )
        user_content = ex.prompt_content()
        if ex.is_mcq:
            if isinstance(user_content, str):
                user_content = f"{user_content}\n\nAnswer:"
            else:
                user_content = list(user_content)
                user_content.append({"type": "text", "text": "\n\nAnswer:"})
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
