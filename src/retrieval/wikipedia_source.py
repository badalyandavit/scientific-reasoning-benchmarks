from __future__ import annotations

import time
import random
import requests

from src.config import WIKIMEDIA_USER_AGENT
from src.retrieval.schemas import Document


_WIKI_API = "https://en.wikipedia.org/w/api.php"


class WikipediaSource:
    def __init__(self, language: str = "en", timeout_s: float = 10.0, max_retries: int = 4):
        self.language = language
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.api = _WIKI_API if language == "en" else f"https://{language}.wikipedia.org/w/api.php"

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": WIKIMEDIA_USER_AGENT,
                "Accept": "application/json",
            }
        )

    def _get_json(self, params: dict) -> dict:
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self.session.get(self.api, params=params, timeout=self.timeout_s)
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
        raise last if last is not None else RuntimeError("Wikipedia request failed")

    def search(self, query: str, top_n: int = 5) -> list[dict]:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": top_n,
            "format": "json",
        }
        data = self._get_json(params)
        return data.get("query", {}).get("search", [])

    def fetch_page_extract(self, pageid: int) -> tuple[str, str]:
        params = {
            "action": "query",
            "pageids": pageid,
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "plain",
            "format": "json",
        }
        data = self._get_json(params)
        pages = data.get("query", {}).get("pages", {})
        page = pages.get(str(pageid), {})
        title = page.get("title", "")
        extract = page.get("extract", "") or ""
        return title, extract

    def build_documents(self, query: str, top_n_pages: int = 5) -> list[Document]:
        hits = self.search(query, top_n=top_n_pages)
        docs: list[Document] = []
        for h in hits:
            pageid = int(h.get("pageid"))
            title, extract = self.fetch_page_extract(pageid)
            if not extract.strip():
                continue
            url = f"https://{self.language}.wikipedia.org/?curid={pageid}"
            docs.append(
                Document(
                    doc_id=f"wikipedia:{self.language}:{pageid}",
                    title=title,
                    text=extract,
                    source="wikipedia",
                    meta={
                        "pageid": pageid,
                        "language": self.language,
                        "query": query,
                        "url": url,
                    },
                )
            )
        return docs
