from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.models.base_client import ChatUsage


@dataclass
class OrchestrationState:
    question: str
    context_blocks: list[str] = field(default_factory=list)
    tool_outputs: dict[str, Any] = field(default_factory=dict)
    llm_response: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    name: str
    success: bool
    skipped: bool = False
    output: Any | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OrchestratorResult:
    text: str
    state: OrchestrationState
    model: str | None = None
    usage: ChatUsage | None = None
