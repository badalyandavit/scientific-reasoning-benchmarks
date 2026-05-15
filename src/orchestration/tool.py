from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from src.orchestration.schemas import OrchestrationState, ToolResult

ToolStage = Literal["pre", "post"]


class Tool(ABC):
    name: str
    stage: ToolStage = "pre"

    @abstractmethod
    def run(self, state: OrchestrationState) -> ToolResult:
        raise NotImplementedError
