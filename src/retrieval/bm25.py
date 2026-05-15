from __future__ import annotations

import math
import re
from collections import Counter

from src.retrieval.schemas import Chunk


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text or "")]


class BM25Index:
    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = float(k1)
        self.b = float(b)
        self.tokens = [_tokenize(chunk.text) for chunk in chunks]
        self.doc_lengths = [len(tokens) for tokens in self.tokens]
        self.avgdl = (sum(self.doc_lengths) / len(self.doc_lengths)) if self.doc_lengths else 0.0
        self.term_counts = [Counter(tokens) for tokens in self.tokens]
        self.idf = self._build_idf()

    def _build_idf(self) -> dict[str, float]:
        doc_freq: Counter[str] = Counter()
        for tokens in self.tokens:
            doc_freq.update(set(tokens))
        doc_count = len(self.tokens)
        return {
            term: math.log(1.0 + (doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def _score(self, query_tokens: list[str], doc_idx: int) -> float:
        if not query_tokens or self.avgdl <= 0.0:
            return 0.0
        counts = self.term_counts[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        score = 0.0
        for term in query_tokens:
            freq = counts.get(term, 0)
            if freq <= 0:
                continue
            denom = freq + self.k1 * (1.0 - self.b + self.b * doc_len / self.avgdl)
            score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1.0) / denom)
        return score

    def topk(self, query: str, k: int) -> list[tuple[int, float]]:
        if k <= 0 or not self.chunks:
            return []
        query_tokens = _tokenize(query)
        pairs = [(idx, self._score(query_tokens, idx)) for idx in range(len(self.chunks))]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs[:k]
