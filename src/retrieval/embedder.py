from __future__ import annotations

from src.models.openai_factory import OpenAIClientConfig, ThreadLocalOpenAIClientFactory
from src.retrieval.cache import JsonlEmbeddingCache


class OpenAIEmbedder:
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        cache_path: str = ".cache/embeddings.jsonl",
        *,
        openai_factory: ThreadLocalOpenAIClientFactory | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
    ):
        self.openai_factory = openai_factory or ThreadLocalOpenAIClientFactory(
            OpenAIClientConfig(api_key=api_key, base_url=base_url, timeout_s=timeout_s)
        )
        self.model = model
        self.cache = JsonlEmbeddingCache(cache_path)

    def embed(self, text: str) -> list[float]:
        t = (text or "").strip()
        if not t:
            return []
        cached = self.cache.get(self.model, t)
        if cached is not None:
            return cached

        resp = self.openai_factory.client().embeddings.create(
            model=self.model,
            input=t,
        )
        vec = resp.data[0].embedding
        self.cache.put(self.model, t, vec)
        return vec
