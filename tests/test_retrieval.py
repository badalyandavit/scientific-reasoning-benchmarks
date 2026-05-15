from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

from src.models.openai_factory import OpenAIClientConfig, ThreadLocalOpenAIClientFactory
from src.orchestration.retrieval_tool import RetrievalTool
from src.retrieval.arxiv_source import ArxivSource, _format_query
from src.retrieval.bm25 import BM25Index
from src.retrieval.cache import JsonlDocumentCache, JsonlEmbeddingCache
from src.retrieval.chunking import chunk_document
from src.retrieval.google_scholar_source import GoogleScholarSource
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.schemas import Chunk, Document
from src.retrieval.wikipedia_source import WikipediaSource


class FakeOpenAI:
    instances: list["FakeOpenAI"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.embedding_calls: list[dict[str, object]] = []
        self.embeddings = SimpleNamespace(create=self._create_embedding)
        FakeOpenAI.instances.append(self)

    def _create_embedding(self, **kwargs):
        self.embedding_calls.append(kwargs)
        text = str(kwargs.get("input", ""))
        lowered = text.lower()
        embedding = [
            float(lowered.count("alpha")),
            float(lowered.count("beta")),
            float(lowered.count("gamma")),
            float(len(lowered)),
        ]
        return SimpleNamespace(data=[SimpleNamespace(embedding=embedding)])


class FakeRetriever:
    def retrieve(self, **kwargs):
        return []


def _doc(doc_id: str, text: str, *, source: str = "test") -> Document:
    return Document(doc_id=doc_id, title=doc_id, text=text, source=source, meta={})


def test_chunk_document_clamps_overlap_to_avoid_stalls() -> None:
    chunks = chunk_document(_doc("d", "abcdefghij"), chunk_size_chars=4, overlap_chars=99)

    assert chunks[0].text == "abcd"
    assert chunks[-1].text == "ghij"
    assert chunks[-1].meta["end_char"] == 10
    assert len(chunks) == 7


def test_bm25_index_ranks_matching_chunks_first() -> None:
    chunks = [
        Chunk("c0", "d0", "d0", "unrelated words", "test", {}),
        Chunk("c1", "d1", "d1", "alpha beta alpha", "test", {}),
        Chunk("c2", "d2", "d2", "beta gamma", "test", {}),
    ]

    ranked = BM25Index(chunks).topk("alpha", k=2)

    assert ranked[0][0] == 1
    assert ranked[0][1] > ranked[1][1]


def test_hybrid_retriever_uses_openai_embedder_and_reuses_chunk_embeddings(tmp_path) -> None:
    FakeOpenAI.instances = []
    openai_factory = ThreadLocalOpenAIClientFactory(
        OpenAIClientConfig(api_key="test-key"),
        client_cls=FakeOpenAI,
    )
    retriever = HybridRetriever(
        openai_factory=openai_factory,
        cache_path=str(tmp_path / "embeddings.jsonl"),
        chunk_size_chars=1000,
        overlap_chars=0,
        bm25_shortlist=3,
        alpha=0.5,
    )
    docs = [
        _doc("alpha", "alpha beta evidence"),
        _doc("beta", "beta gamma evidence"),
        _doc("gamma", "gamma evidence"),
    ]

    results = retriever.retrieve("alpha", docs, top_k=2, use_mmr=True)

    assert len(results) == 2
    assert results[0].chunk.doc_id == "alpha"
    assert len(FakeOpenAI.instances) == 1
    call_counts = Counter(str(call["input"]) for call in FakeOpenAI.instances[0].embedding_calls)
    assert call_counts["alpha"] == 1
    for doc in docs:
        assert call_counts[doc.text] == 1


def test_jsonl_caches_round_trip_and_dedupe(tmp_path) -> None:
    embedding_cache = JsonlEmbeddingCache(tmp_path / "embeddings.jsonl")
    embedding_cache.put("model", "text", [1.0, 2.0])
    embedding_cache.put("model", "text", [9.0])

    assert embedding_cache.get("model", "text") == [1.0, 2.0]
    assert len((tmp_path / "embeddings.jsonl").read_text(encoding="utf-8").splitlines()) == 1

    document_cache = JsonlDocumentCache(tmp_path / "documents.jsonl")
    doc = _doc("doc-1", "alpha text", source="wikipedia")
    document_cache.put("source", "query", [doc, doc])

    assert document_cache.get("source", "query") == [doc]
    rows = [json.loads(line) for line in (tmp_path / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["doc"]["doc_id"] == "doc-1"


def test_retrieval_tool_cache_keys_include_source_parameters(tmp_path) -> None:
    tool = RetrievalTool(
        source=WikipediaSource(language="fr"),
        retriever=FakeRetriever(),
        pages=7,
        scholar_results=3,
        arxiv_results=4,
        arxiv_sort_by="submittedDate",
        arxiv_sort_order="ascending",
        use_cache=False,
        cache_path=str(tmp_path / "documents.jsonl"),
    )

    scholar = GoogleScholarSource(api_key="test-key")
    arxiv = ArxivSource(rate_limit_s=0)

    assert tool._source_key(tool.source) == "wikipedia:fr:pages=7"
    assert tool._source_key(scholar) == "google_scholar:results=3"
    assert tool._source_key(arxiv) == "arxiv:results=4:sort=submittedDate:ascending"


def test_arxiv_plain_multiword_queries_use_explicit_and_terms() -> None:
    assert _format_query("quantum computing") == "all:quantum AND all:computing"
    assert _format_query('quantum "error correction"') == 'all:quantum AND all:"error correction"'
    assert _format_query("single") == "all:single"


def test_arxiv_advanced_queries_are_preserved() -> None:
    assert _format_query("ti:checkerboard AND au:del_maestro") == "ti:checkerboard AND au:del_maestro"
    assert _format_query("cat:cs.LG") == "cat:cs.LG"
