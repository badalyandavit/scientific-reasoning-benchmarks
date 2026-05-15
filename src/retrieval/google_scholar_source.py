from __future__ import annotations

import hashlib
import random
import time
from typing import Any

import requests

from src.config import SERPAPI_API_KEY
from src.retrieval.schemas import Document


_SERPAPI_URL = "https://serpapi.com/search.json"


def _hash_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


class GoogleScholarSource:
    def __init__(
        self,
        api_key: str | None = None,
        timeout_s: float = 10.0,
        max_retries: int = 4,
    ):
        self.api_key = api_key or SERPAPI_API_KEY
        if not self.api_key:
            raise RuntimeError("SERPAPI_API_KEY not set.")
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def _get_json(self, params: dict[str, Any]) -> dict[str, Any]:
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self.session.get(_SERPAPI_URL, params=params, timeout=self.timeout_s)
                if r.status_code in (429, 503):
                    sleep_s = (2**attempt) + random.random() * 0.25
                    time.sleep(sleep_s)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last = e
                sleep_s = (2**attempt) + random.random() * 0.25
                time.sleep(sleep_s)
        raise last if last is not None else RuntimeError("SerpApi request failed")

    def search(self, query: str, top_n: int = 5) -> list[dict[str, Any]]:
        params = {
            "engine": "google_scholar",
            "q": query,
            "api_key": self.api_key,
            "num": top_n,
        }
        data = self._get_json(params)
        return data.get("organic_results", []) or []

    def build_documents(self, query: str, top_n_results: int = 5, top_n: int | None = None) -> list[Document]:
        if top_n is not None:
            top_n_results = top_n
        hits = self.search(query, top_n=top_n_results)
        docs: list[Document] = []
        for i, h in enumerate(hits):
            title = str(h.get("title", "") or "").strip()
            snippet = str(h.get("snippet", "") or "").strip()
            pub = h.get("publication_info", {}) or {}
            summary = str(pub.get("summary", "") or "").strip()

            parts = [p for p in (snippet, summary) if p]
            if not parts:
                continue
            text = "\n".join(parts)

            link = str(h.get("link", "") or "")
            result_id = str(h.get("result_id", "") or "")
            doc_id_seed = result_id or link or f"{query}:{i}"
            doc_id = f"scholar:{_hash_id(doc_id_seed)}"

            meta = {
                "position": i,
                "link": link or None,
                "url": link or None,
                "result_id": result_id or None,
                "publication_info": pub or None,
                "query": query,
            }
            docs.append(
                Document(
                    doc_id=doc_id,
                    title=title or "Untitled",
                    text=text,
                    source="google_scholar",
                    meta=meta,
                )
            )
        return docs
