from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


AnswerMode = Literal["mcq", "short_answer"]
ScorerType = Literal[
    "mcq_label_match",
    "short_answer_exact_or_normalized_match",
    "judge_model_score",
]
ReasoningProfile = Literal["legacy_mmlu", "general", "hle"]


@dataclass(slots=True)
class BenchmarkChoice:
    key: str
    text: str = ""

    def rendered(self) -> str:
        option_text = self.text.strip()
        return f"{self.key}. {option_text}" if option_text else self.key


@dataclass(slots=True)
class BenchmarkMedia:
    kind: Literal["image"] = "image"
    url: str | None = None
    path: str | None = None
    caption: str = ""
    mime_type: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class QueryExample:
    example_id: str
    query: str
    label_space: list[str] = field(default_factory=list)
    gold_label: str | None = None
    support_facts: list[str] = field(default_factory=list)
    answer_mode: AnswerMode = "mcq"
    choices: list[BenchmarkChoice] = field(default_factory=list)
    media: list[BenchmarkMedia] = field(default_factory=list)
    subject: str | None = None
    reference_answer: str | None = None
    reference_aliases: list[str] = field(default_factory=list)
    scorer_type: ScorerType | str | None = None
    scorer_config: dict[str, object] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    reasoning_profile: ReasoningProfile | str = "legacy_mmlu"

    def __post_init__(self) -> None:
        if self.answer_mode not in {"mcq", "short_answer"}:
            raise ValueError(f"Unsupported answer_mode: {self.answer_mode}")

        normalized_choices: list[BenchmarkChoice] = []
        for item in self.choices:
            if isinstance(item, BenchmarkChoice):
                normalized_choices.append(item)
            elif isinstance(item, dict):
                normalized_choices.append(
                    BenchmarkChoice(
                        key=str(item.get("key", item.get("label", ""))).strip(),
                        text=str(item.get("text", item.get("value", ""))).strip(),
                    )
                )
            else:
                normalized_choices.append(BenchmarkChoice(key=str(item).strip(), text=""))
        self.choices = [choice for choice in normalized_choices if choice.key]

        if self.answer_mode == "mcq":
            if not self.choices and self.label_space:
                self.choices = [BenchmarkChoice(key=str(label).strip(), text="") for label in self.label_space if str(label).strip()]
            if not self.label_space and self.choices:
                self.label_space = [choice.key for choice in self.choices]
            if self.reference_answer is None and self.gold_label is not None:
                self.reference_answer = str(self.gold_label).strip() or None
            if self.gold_label is None and self.reference_answer is not None:
                self.gold_label = str(self.reference_answer).strip() or None
        else:
            self.label_space = []
            self.choices = []
            if self.reference_answer is None and self.gold_label is not None:
                self.reference_answer = str(self.gold_label).strip() or None
            self.gold_label = self.reference_answer

        if self.scorer_type is None:
            self.scorer_type = (
                "mcq_label_match"
                if self.answer_mode == "mcq"
                else "short_answer_exact_or_normalized_match"
            )

    @property
    def prompt_text(self) -> str:
        return self.query

    @property
    def is_mcq(self) -> bool:
        return self.answer_mode == "mcq"

    @property
    def answer_options(self) -> list[BenchmarkChoice]:
        return list(self.choices)

    def rendered_query(self) -> str:
        if self.answer_mode != "mcq" or not self.choices:
            return self.query
        has_option_block = "Options:" in self.query or any(choice.rendered() in self.query for choice in self.choices)
        if has_option_block:
            return self.query
        options_block = "\n".join(choice.rendered() for choice in self.choices)
        return f"{self.query}\n\nOptions:\n{options_block}"

    def reference_answers(self) -> list[str]:
        values: list[str] = []
        if self.reference_answer is not None and str(self.reference_answer).strip():
            values.append(str(self.reference_answer).strip())
        values.extend(str(item).strip() for item in self.reference_aliases if str(item).strip())
        return values


@dataclass(slots=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(slots=True)
class ModelResponse:
    text: str
    usage: Usage
    latency_s: float
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class RuntimeAnswer:
    answer_text: str | None = None
    normalized_answer: str | None = None
    label: str | None = None
    confidence: float = 0.0
    claims: list[str] = field(default_factory=list)
    explanation: str = ""
    abstained: bool = True
    evidence_refs: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=lambda: Usage(input_tokens=0, output_tokens=0))
    latency_s: float = 0.0
    raw_text: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.abstained:
            self.label = None
            if self.normalized_answer is None:
                self.answer_text = None
        if self.answer_text is None and self.normalized_answer is not None:
            self.answer_text = self.normalized_answer
        if self.normalized_answer is None:
            if self.label is not None:
                self.normalized_answer = self.label
            elif self.answer_text is not None and str(self.answer_text).strip():
                self.normalized_answer = str(self.answer_text).strip()
