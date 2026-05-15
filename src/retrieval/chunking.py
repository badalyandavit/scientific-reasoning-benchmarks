from __future__ import annotations

from src.retrieval.schemas import Chunk, Document


def chunk_document(
    doc: Document,
    chunk_size_chars: int = 1200,
    overlap_chars: int = 200,
) -> list[Chunk]:
    text = (doc.text or "").strip()
    if not text:
        return []
    chunk_size_chars = max(1, int(chunk_size_chars))
    overlap_chars = max(0, min(int(overlap_chars), chunk_size_chars - 1))

    chunks: list[Chunk] = []
    n = len(text)
    start = 0
    k = 0

    while start < n:
        end = min(n, start + chunk_size_chars)
        chunk_text = text[start:end].strip()
        if chunk_text:
            cid = f"{doc.doc_id}::chunk{k}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=chunk_text,
                    source=doc.source,
                    meta={**doc.meta, "start_char": start, "end_char": end},
                )
            )
            k += 1
        if end == n:
            break
        start = max(0, end - overlap_chars)

    return chunks
