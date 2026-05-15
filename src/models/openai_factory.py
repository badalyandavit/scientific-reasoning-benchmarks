from __future__ import annotations

import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OpenAIClientConfig:
    api_key: str | None = None
    base_url: str | None = None
    timeout_s: float | None = None

    def client_kwargs(self) -> dict[str, object]:
        api_key = self.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY. Set the environment variable or pass api_key in config.")
        kwargs: dict[str, object] = {"api_key": api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.timeout_s is not None:
            kwargs["timeout"] = self.timeout_s
        return kwargs


class ThreadLocalOpenAIClientFactory:
    def __init__(
        self,
        config: OpenAIClientConfig | None = None,
        *,
        client_cls: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or OpenAIClientConfig()
        self._client_kwargs = self.config.client_kwargs()
        self._client_cls = client_cls
        self._thread_local = threading.local()

    def client(self) -> Any:
        client = getattr(self._thread_local, "client", None)
        if client is None:
            client_cls = self._client_cls
            if client_cls is None:
                try:
                    from openai import OpenAI
                except ImportError as exc:
                    raise RuntimeError("OpenAI client requested but package 'openai' is not installed.") from exc
                client_cls = OpenAI
            client = client_cls(**self._client_kwargs)
            self._thread_local.client = client
        return client
