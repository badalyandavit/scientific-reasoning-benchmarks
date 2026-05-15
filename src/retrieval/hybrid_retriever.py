from __future__ import annotations

import math
from collections.abc import Callable

from src.models.openai_factory import ThreadLocalOpenAIClientFactory
from src.retrieval.bm25 import BM25Index
from src.retrieval.chunking import chunk_document
from src.retrieval.schemas import Chunk, Document, RetrievedChunk


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    size = min(len(a), len(b))
    if size == 0:
        return 0.0
    dot = sum(float(a[i]) * float(b[i]) for i in range(size))
    norm_a = math.sqrt(sum(float(x) * float(x) for x in a[:size]))
    norm_b = math.sqrt(sum(float(x) * float(x) for x in b[:size]))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _minmax_norm(xs: list[float]) -> list[float]:
    if not xs:
        return []
    mn = min(xs)
    mx = max(xs)
    if mx <= mn:
        return [0.0 for _ in xs]
    return [(x - mn) / (mx - mn) for x in xs]


def mmr_select(
    items: list[RetrievedChunk],
    k: int,
    lambda_rel: float = 0.7,
    sim_fn: Callable[[RetrievedChunk, RetrievedChunk], float] | None = None,
) -> list[RetrievedChunk]:
    if k <= 0 or not items:
        return []
    sim_fn = sim_fn or (lambda a, b: 0.0)
    selected: list[RetrievedChunk] = []
    remaining = items[:]

    selected.append(remaining.pop(0))

    while remaining and len(selected) < k:
        best_i = None
        best_score = -1e18
        for i, cand in enumerate(remaining):
            rel = cand.score_final
            div = 0.0
            for s in selected:
                div = max(div, sim_fn(cand, s))
            score = lambda_rel * rel - (1.0 - lambda_rel) * div
            if score > best_score:
                best_score = score
                best_i = i
        selected.append(remaining.pop(best_i))
    return selected


class HybridRetriever:
    def __init__(
        self,
        embed_model: str = "text-embedding-3-small",
        cache_path: str = ".cache/embeddings.jsonl",
        chunk_size_chars: int = 1200,
        overlap_chars: int = 200,
        bm25_shortlist: int = 30,
        alpha: float = 0.5,
        openai_factory: ThreadLocalOpenAIClientFactory | None = None,
    ):
        from src.retrieval.embedder import OpenAIEmbedder

        self.embedder = OpenAIEmbedder(model=embed_model, cache_path=cache_path, openai_factory=openai_factory)
        self.chunk_size_chars = int(chunk_size_chars)
        self.overlap_chars = int(overlap_chars)
        self.bm25_shortlist = int(bm25_shortlist)
        self.alpha = float(alpha)

    def _chunk_docs(self, docs: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for d in docs:
            chunks.extend(
                chunk_document(
                    d,
                    chunk_size_chars=self.chunk_size_chars,
                    overlap_chars=self.overlap_chars,
                )
        )
        return chunks

    def _chunk_embedding(self, chunk: Chunk, cache: dict[str, list[float]]) -> list[float]:
        if chunk.chunk_id not in cache:
            cache[chunk.chunk_id] = self.embedder.embed(chunk.text)
        return cache[chunk.chunk_id]

    def retrieve(
        self,
        query: str,
        docs: list[Document],
        top_k: int = 6,
        use_mmr: bool = True,
    ) -> list[RetrievedChunk]:
        chunks = self._chunk_docs(docs)
        if not chunks:
            return []

        bm25 = BM25Index(chunks)
        shortlist = bm25.topk(query, k=min(self.bm25_shortlist, len(chunks)))
        if not shortlist:
            return []

        q_emb = self.embedder.embed(query)

        bm25_scores = [float(s) for _, s in shortlist]
        bm25_norm = _minmax_norm(bm25_scores)

        chunk_embeddings: dict[str, list[float]] = {}
        embed_scores = []
        for (idx, _s) in shortlist:
            c = chunks[idx]
            e = self._chunk_embedding(c, chunk_embeddings)
            embed_scores.append(_cosine(q_emb, e))
        embed_norm = _minmax_norm(embed_scores)

        retrieved: list[RetrievedChunk] = []
        for j, ((idx, s_bm25), _bn, _en) in enumerate(zip(shortlist, bm25_norm, embed_norm)):
            c = chunks[idx]
            final = self.alpha * _bn + (1.0 - self.alpha) * _en
            retrieved.append(
                RetrievedChunk(
                    chunk=c,
                    score_bm25=float(s_bm25),
                    score_embed=float(embed_scores[j]),
                    score_final=float(final),
                )
            )

        retrieved.sort(key=lambda r: r.score_final, reverse=True)

        if not use_mmr:
            return retrieved[:top_k]

        def sim(a: RetrievedChunk, b: RetrievedChunk) -> float:
            ea = self._chunk_embedding(a.chunk, chunk_embeddings)
            eb = self._chunk_embedding(b.chunk, chunk_embeddings)
            return _cosine(ea, eb)

        return mmr_select(retrieved, k=top_k, lambda_rel=0.75, sim_fn=sim)
