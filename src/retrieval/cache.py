from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.retrieval.schemas import Document
from src.utils.io import append_jsonl


def _key(model: str, text: str) -> str:
    h = hashlib.sha1()
    h.update(model.encode("utf-8"))
    h.update(b"\n")
    h.update(text.encode("utf-8", errors="ignore"))
    return h.hexdigest()


class JsonlEmbeddingCache:
    def __init__(self, path: str = ".cache/embeddings.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, list[float]] = {}
        self._loaded = False
        self._lock = threading.RLock()

    def _load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if not self.path.exists():
                return
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = obj.get("key")
                    v = obj.get("vec")
                    if isinstance(k, str) and isinstance(v, list):
                        self._mem[k] = v

    def get(self, model: str, text: str) -> list[float] | None:
        self._load()
        with self._lock:
            return self._mem.get(_key(model, text))

    def put(self, model: str, text: str, vec: list[float]) -> None:
        self._load()
        with self._lock:
            k = _key(model, text)
            if k in self._mem:
                return
            self._mem[k] = vec
            append_jsonl(self.path, {"key": k, "vec": vec})


@dataclass(frozen=True)
class CachedDocument:
    source_key: str
    query: str
    doc: Document
    ts: float


def _doc_to_dict(doc: Document) -> dict:
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "text": doc.text,
        "source": doc.source,
        "meta": doc.meta,
    }


def _doc_from_dict(obj: dict) -> Document:
    return Document(
        doc_id=str(obj.get("doc_id", "")),
        title=str(obj.get("title", "")),
        text=str(obj.get("text", "")),
        source=str(obj.get("source", "")),
        meta=obj.get("meta", {}) or {},
    )


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    tokens: list[str] = []
    buf = []
    for ch in text.lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                tokens.append("".join(buf))
                buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


class JsonlDocumentCache:
    def __init__(self, path: str = ".cache/documents.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._loaded = False
        self._by_key: dict[tuple[str, str], list[Document]] = {}
        self._seen_by_key: dict[tuple[str, str], set[str]] = {}
        self._entries: list[CachedDocument] = []
        self._lock = threading.RLock()

    def _load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if not self.path.exists():
                return
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    source_key = str(obj.get("source_key", "") or "")
                    query = str(obj.get("query", "") or "")
                    doc_obj = obj.get("doc")
                    ts = float(obj.get("ts", 0.0) or 0.0)
                    if not source_key or not query or not isinstance(doc_obj, dict):
                        continue
                    doc = _doc_from_dict(doc_obj)
                    key = (source_key, query)
                    self._by_key.setdefault(key, []).append(doc)
                    self._seen_by_key.setdefault(key, set()).add(doc.doc_id)
                    self._entries.append(CachedDocument(source_key=source_key, query=query, doc=doc, ts=ts))

    def get(self, source_key: str, query: str) -> list[Document]:
        self._load()
        with self._lock:
            key = (source_key, query)
            return list(self._by_key.get(key, []))

    def put(self, source_key: str, query: str, docs: Iterable[Document]) -> None:
        self._load()
        with self._lock:
            key = (source_key, query)
            seen = self._seen_by_key.setdefault(key, set())
            to_write = []
            for doc in docs:
                if doc.doc_id in seen:
                    continue
                seen.add(doc.doc_id)
                self._by_key.setdefault(key, []).append(doc)
                entry = {"source_key": source_key, "query": query, "doc": _doc_to_dict(doc), "ts": time.time()}
                to_write.append(entry)
                self._entries.append(CachedDocument(source_key=source_key, query=query, doc=doc, ts=entry["ts"]))
            if not to_write:
                return
            append_jsonl(self.path, to_write)

    def search(
        self,
        query: str,
        top_n: int = 10,
        source_filter: set[str] | None = None,
    ) -> list[Document]:
        self._load()
        with self._lock:
            q_tokens = _tokenize(query)
            if not q_tokens:
                return []
            q_set = set(q_tokens)

            scored = []
            for entry in self._entries:
                if source_filter and entry.source_key not in source_filter:
                    continue
                doc = entry.doc
                tokens = _tokenize(f"{doc.title} {doc.text}")
                if not tokens:
                    continue
                score = 0
                for tok in tokens:
                    if tok in q_set:
                        score += 1
                if score > 0:
                    scored.append((score, doc))

            scored.sort(key=lambda x: x[0], reverse=True)
            results = []
            seen_ids = set()
            for _score, doc in scored:
                if doc.doc_id in seen_ids:
                    continue
                seen_ids.add(doc.doc_id)
                results.append(doc)
                if len(results) >= top_n:
                    break
            return results
