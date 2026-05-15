from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score_bm25: float | None
    score_embed: float | None
    score_final: float
