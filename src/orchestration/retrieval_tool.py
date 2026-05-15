from __future__ import annotations

from src.config import DOCUMENT_CACHE_PATH
from src.orchestration.tool import Tool
from src.orchestration.schemas import OrchestrationState, ToolResult
from src.retrieval.cache import JsonlDocumentCache
from src.retrieval.arxiv_source import ArxivSource
from src.retrieval.google_scholar_source import GoogleScholarSource
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.schemas import RetrievedChunk
from src.retrieval.wikipedia_source import WikipediaSource


def _format_retrieved_chunks(chunks: list[RetrievedChunk], max_chars: int | None) -> str:
    blocks = []
    for i, rc in enumerate(chunks, start=1):
        c = rc.chunk
        header = f"[{i}] {c.title} ({c.source}, {c.chunk_id})"
        text = (c.text or "").strip()
        if not text:
            continue
        blocks.append(f"{header}\n{text}")
    context = "\n\n".join(blocks).strip()
    if max_chars is None or len(context) <= max_chars:
        return context
    clipped = context[:max_chars].rstrip()
    return f"{clipped}\n\n[context truncated]"


class RetrievalTool(Tool):
    name = "retrieval"
    stage = "pre"

    def __init__(
        self,
        source: WikipediaSource | None = None,
        retriever: HybridRetriever | None = None,
        top_k: int = 6,
        pages: int = 5,
        use_mmr: bool = True,
        max_context_chars: int | None = 8000,
        include_scholar: bool = False,
        scholar_results: int = 5,
        include_arxiv: bool = False,
        arxiv_results: int = 5,
        arxiv_sort_by: str = "relevance",
        arxiv_sort_order: str = "descending",
        sources: list[object] | None = None,
        use_cache: bool = True,
        cache_path: str = DOCUMENT_CACHE_PATH,
        use_local_kb: bool = False,
        local_kb_max_docs: int = 12,
    ):
        self.source = source or WikipediaSource(language="en")
        self.retriever = retriever or HybridRetriever()
        self.top_k = int(top_k)
        self.pages = int(pages)
        self.use_mmr = bool(use_mmr)
        self.max_context_chars = max_context_chars
        self.include_scholar = bool(include_scholar)
        self.scholar_results = int(scholar_results)
        self.include_arxiv = bool(include_arxiv)
        self.arxiv_results = int(arxiv_results)
        self.arxiv_sort_by = str(arxiv_sort_by)
        self.arxiv_sort_order = str(arxiv_sort_order)
        self._scholar_error: str | None = None
        self._arxiv_error: str | None = None
        self.sources = sources or self._default_sources()
        self.use_cache = bool(use_cache)
        self.use_local_kb = bool(use_local_kb)
        self.local_kb_max_docs = int(local_kb_max_docs)
        self.cache = JsonlDocumentCache(path=cache_path)

    def _default_sources(self) -> list[object]:
        sources: list[object] = [self.source]
        if self.include_scholar:
            try:
                sources.append(GoogleScholarSource())
            except Exception as exc:
                self._scholar_error = str(exc)
        if self.include_arxiv and not isinstance(self.source, ArxivSource):
            try:
                sources.append(ArxivSource())
            except Exception as exc:
                self._arxiv_error = str(exc)
        return sources

    def run(self, state: OrchestrationState) -> ToolResult:
        try:
            docs: list = []
            source_stats: dict[str, dict[str, object]] = {}
            for src in self.sources:
                name = src.__class__.__name__
                source_key = self._source_key(src)
                try:
                    src_docs: list = []
                    cached_docs = []
                    if self.use_cache:
                        cached_docs = self.cache.get(source_key, state.question)
                    if cached_docs:
                        src_docs = cached_docs
                        source_stats[name] = {"count": len(src_docs), "cached": True}
                    else:
                        if isinstance(src, WikipediaSource):
                            src_docs = src.build_documents(state.question, top_n_pages=self.pages)
                        elif isinstance(src, GoogleScholarSource):
                            src_docs = src.build_documents(state.question, top_n_results=self.scholar_results)
                        elif isinstance(src, ArxivSource):
                            src_docs = src.build_documents(
                                state.question,
                                max_results=self.arxiv_results,
                                sort_by=self.arxiv_sort_by,
                                sort_order=self.arxiv_sort_order,
                            )
                        else:
                            try:
                                src_docs = src.build_documents(state.question, top_n=self.pages)
                            except TypeError:
                                src_docs = src.build_documents(state.question)
                        if self.use_cache and src_docs:
                            self.cache.put(source_key, state.question, src_docs)
                        source_stats[name] = {"count": len(src_docs), "cached": False}
                    docs.extend(src_docs)
                except Exception as exc:
                    source_stats[name] = {"error": str(exc)}
            if self._scholar_error:
                source_stats["GoogleScholarSource"] = {"error": self._scholar_error}
            if self._arxiv_error:
                source_stats["ArxivSource"] = {"error": self._arxiv_error}

            if self.use_local_kb:
                local_docs = self.cache.search(state.question, top_n=self.local_kb_max_docs)
                if local_docs:
                    seen_ids = {d.doc_id for d in docs}
                    added = 0
                    for doc in local_docs:
                        if doc.doc_id in seen_ids:
                            continue
                        docs.append(doc)
                        seen_ids.add(doc.doc_id)
                        added += 1
                    source_stats["local_kb"] = {"count": added, "cached": True}

            chunks = self.retriever.retrieve(
                query=state.question,
                docs=docs,
                top_k=self.top_k,
                use_mmr=self.use_mmr,
            )
            context = _format_retrieved_chunks(chunks, self.max_context_chars)
            payload = {
                "documents": docs,
                "chunks": chunks,
                "context": context,
                "source_stats": source_stats,
            }
            state.tool_outputs[self.name] = payload
            if context:
                state.context_blocks.append(context)
            return ToolResult(
                name=self.name,
                success=True,
                output=payload,
                metadata={
                    "doc_count": len(docs),
                    "chunk_count": len(chunks),
                    "top_k": self.top_k,
                    "source_stats": source_stats,
                },
            )
        except Exception as exc:
            err = str(exc)
            state.tool_outputs[self.name] = {"error": err}
            return ToolResult(
                name=self.name,
                success=False,
                error=err,
                metadata={"params": self._params_snapshot()},
            )

    def _params_snapshot(self) -> dict[str, object]:
        return {
            "top_k": self.top_k,
            "pages": self.pages,
            "use_mmr": self.use_mmr,
            "max_context_chars": self.max_context_chars,
            "include_scholar": self.include_scholar,
            "scholar_results": self.scholar_results,
            "include_arxiv": self.include_arxiv,
            "arxiv_results": self.arxiv_results,
            "arxiv_sort_by": self.arxiv_sort_by,
            "arxiv_sort_order": self.arxiv_sort_order,
            "use_cache": self.use_cache,
            "use_local_kb": self.use_local_kb,
            "local_kb_max_docs": self.local_kb_max_docs,
        }

    def _source_key(self, src: object) -> str:
        if isinstance(src, WikipediaSource):
            return f"wikipedia:{src.language}:pages={self.pages}"
        if isinstance(src, GoogleScholarSource):
            return f"google_scholar:results={self.scholar_results}"
        if isinstance(src, ArxivSource):
            return (
                f"arxiv:results={self.arxiv_results}:"
                f"sort={self.arxiv_sort_by}:{self.arxiv_sort_order}"
            )
        return src.__class__.__name__.lower()
