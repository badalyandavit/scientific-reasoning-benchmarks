from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .schemas import Usage


@dataclass(slots=True)
class ModelPricing:
    input_price_per_1k_tokens: float
    output_price_per_1k_tokens: float

    def cost_usd(self, usage: Usage) -> float:
        return (
            usage.input_tokens / 1000.0 * self.input_price_per_1k_tokens
            + usage.output_tokens / 1000.0 * self.output_price_per_1k_tokens
        )


class PriceBook:
    def __init__(self, mapping: dict[str, ModelPricing]) -> None:
        self.mapping = mapping

    @classmethod
    def from_json(cls, path: str | Path) -> "PriceBook":
        raw = json.loads(Path(path).read_text())
        mapping = {name: ModelPricing(**cfg) for name, cfg in raw.items()}
        return cls(mapping)

    def pricing_for(self, model_name: str) -> ModelPricing:
        if model_name not in self.mapping:
            raise KeyError(f"Unknown model pricing for {model_name}")
        return self.mapping[model_name]
