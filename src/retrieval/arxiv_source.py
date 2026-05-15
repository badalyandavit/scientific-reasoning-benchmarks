from __future__ import annotations

import random
import re
import threading
import time
import requests
import xml.etree.ElementTree as ET
from typing import Any

from src.retrieval.schemas import Document


_ARXIV_API = "http://export.arxiv.org/api/query"
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"
_VALID_SORT_BY = {"relevance", "lastUpdatedDate", "submittedDate"}
_VALID_SORT_ORDER = {"ascending", "descending"}
_MAX_RESULTS_PER_REQUEST = 2000


def _strip(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _extract_arxiv_id(url: str) -> str:
    if not url:
        return ""
    parts = url.rstrip("/").split("/")
    return parts[-1] if parts else url


def _plain_query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for quoted, bare in re.findall(r'"([^"]+)"|([A-Za-z0-9][A-Za-z0-9_.+-]*)', query):
        term = _strip(quoted or bare)
        if term:
            terms.append(term)
    return terms


def _format_plain_term(term: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_.]+", term):
        return term
    return f'"{term.replace(chr(34), "").strip()}"'


def _format_query(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return ""
    if re.search(r"\b(?:ti|au|abs|cat|all|id|jr|rn):", q) or re.search(r"\b(?:AND|OR|ANDNOT)\b", q):
        return q
    terms = _plain_query_terms(q)
    if not terms:
        return f'all:"{q.replace(chr(34), "").strip()}"'
    return " AND ".join(f"all:{_format_plain_term(term)}" for term in terms)


class ArxivSource:
    _request_lock = threading.Lock()
    _last_request_ts: float | None = None

    def __init__(
        self,
        timeout_s: float = 10.0,
        max_retries: int = 4,
        rate_limit_s: float = 3.0,
    ):
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.rate_limit_s = float(rate_limit_s)
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/atom+xml"})

    def _wait_rate_limit(self) -> None:
        if ArxivSource._last_request_ts is None:
            return
        elapsed = time.time() - ArxivSource._last_request_ts
        if elapsed < self.rate_limit_s:
            time.sleep(self.rate_limit_s - elapsed)

    def _get(self, params: dict[str, Any]) -> str:
        last = None
        for attempt in range(self.max_retries):
            try:
                with ArxivSource._request_lock:
                    self._wait_rate_limit()
                    r = self.session.get(_ARXIV_API, params=params, timeout=self.timeout_s)
                    ArxivSource._last_request_ts = time.time()
                if r.status_code in (429, 503):
                    sleep_s = (2**attempt) + random.random() * 0.25
                    time.sleep(sleep_s)
                    continue
                r.raise_for_status()
                return r.text
            except Exception as e:
                last = e
                sleep_s = (2**attempt) + random.random() * 0.25
                time.sleep(sleep_s)
        raise last if last is not None else RuntimeError("arXiv request failed")

    def search(
        self,
        query: str,
        max_results: int = 5,
        start: int = 0,
        sort_by: str = "relevance",
        sort_order: str = "descending",
    ) -> list[dict[str, Any]]:
        start = int(start)
        max_results = int(max_results)
        if start < 0:
            raise ValueError("arXiv start must be >= 0.")
        if max_results < 0:
            raise ValueError("arXiv max_results must be >= 0.")
        if max_results > _MAX_RESULTS_PER_REQUEST:
            raise ValueError(f"arXiv max_results must be <= {_MAX_RESULTS_PER_REQUEST} for a single request.")
        if sort_by not in _VALID_SORT_BY:
            raise ValueError(f"Unsupported arXiv sort_by={sort_by!r}. Expected one of {sorted(_VALID_SORT_BY)}.")
        if sort_order not in _VALID_SORT_ORDER:
            raise ValueError(f"Unsupported arXiv sort_order={sort_order!r}. Expected one of {sorted(_VALID_SORT_ORDER)}.")

        search_query = _format_query(query)
        if not search_query:
            return []
        params = {
            "search_query": search_query,
            "start": start,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }
        xml_text = self._get(params)
        return self._parse_entries(xml_text, query=query)

    def _parse_entries(self, xml_text: str, query: str) -> list[dict[str, Any]]:
        root = ET.fromstring(xml_text)
        entries = []
        for entry in root.findall(f"{_ATOM_NS}entry"):
            eid = _strip(entry.findtext(f"{_ATOM_NS}id"))
            title = _strip(entry.findtext(f"{_ATOM_NS}title"))
            summary = _strip(entry.findtext(f"{_ATOM_NS}summary"))
            if title.casefold() == "error" or "/api/errors#" in eid:
                raise RuntimeError(f"arXiv API error: {summary or eid}")
            published = _strip(entry.findtext(f"{_ATOM_NS}published"))
            updated = _strip(entry.findtext(f"{_ATOM_NS}updated"))
            comment = _strip(entry.findtext(f"{_ARXIV_NS}comment"))
            journal_ref = _strip(entry.findtext(f"{_ARXIV_NS}journal_ref"))
            doi = _strip(entry.findtext(f"{_ARXIV_NS}doi"))
            primary_category_node = entry.find(f"{_ARXIV_NS}primary_category")
            primary_category = primary_category_node.attrib.get("term", "") if primary_category_node is not None else ""

            authors = []
            for au in entry.findall(f"{_ATOM_NS}author"):
                name = _strip(au.findtext(f"{_ATOM_NS}name"))
                if name:
                    authors.append(name)

            categories = []
            for cat in entry.findall(f"{_ATOM_NS}category"):
                term = cat.attrib.get("term")
                if term:
                    categories.append(term)

            links = entry.findall(f"{_ATOM_NS}link")
            abs_url = ""
            pdf_url = ""
            for link in links:
                rel = link.attrib.get("rel", "")
                href = link.attrib.get("href", "")
                title_attr = link.attrib.get("title", "")
                if rel == "alternate" and not abs_url:
                    abs_url = href
                if title_attr == "pdf":
                    pdf_url = href

            arxiv_id = _extract_arxiv_id(eid or abs_url)
            entries.append(
                {
                    "id": arxiv_id,
                    "entry_id": eid,
                    "title": title,
                    "summary": summary,
                    "published": published,
                    "updated": updated,
                    "authors": authors,
                    "categories": categories,
                    "primary_category": primary_category,
                    "comment": comment,
                    "journal_ref": journal_ref,
                    "doi": doi,
                    "url": abs_url,
                    "pdf_url": pdf_url,
                    "query": query,
                }
            )
        return entries

    def build_documents(
        self,
        query: str,
        max_results: int = 5,
        start: int = 0,
        sort_by: str = "relevance",
        sort_order: str = "descending",
        top_n: int | None = None,
    ) -> list[Document]:
        if top_n is not None:
            max_results = top_n
        hits = self.search(
            query=query,
            max_results=max_results,
            start=start,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        docs: list[Document] = []
        for h in hits:
            if not h.get("summary"):
                continue
            meta = {
                "arxiv_id": h.get("id"),
                "entry_id": h.get("entry_id"),
                "url": h.get("url"),
                "pdf_url": h.get("pdf_url"),
                "published": h.get("published"),
                "updated": h.get("updated"),
                "authors": h.get("authors"),
                "categories": h.get("categories"),
                "primary_category": h.get("primary_category"),
                "comment": h.get("comment"),
                "journal_ref": h.get("journal_ref"),
                "doi": h.get("doi"),
                "query": h.get("query"),
            }
            docs.append(
                Document(
                    doc_id=f"arxiv:{h.get('id')}",
                    title=h.get("title") or "Untitled",
                    text=h.get("summary") or "",
                    source="arxiv",
                    meta=meta,
                )
            )
        return docs
