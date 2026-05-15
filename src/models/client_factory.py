from __future__ import annotations

import os
from typing import Any

from src.models.base_client import BaseLLMClient
from src.models.huggingface_client import HuggingFaceClient
from src.models.openai_client import OpenAIClient

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional import safety
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

_OPENAI_ALIASES = {"openai", "oa"}
_HF_ALIASES = {"hf", "huggingface", "hugging-face", "hugging_face"}
_NIM_ALIASES = {"nim", "nvidia", "nvidia-nim", "nvidia_nim"}
_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
_NIM_DEFAULT_MODEL = "deepseek-ai/deepseek-v4-pro"
_PREFIXES = {
    "openai:": "openai",
    "oa:": "openai",
    "nim:": "nvidia_nim",
    "nvidia:": "nvidia_nim",
    "nvidia-nim:": "nvidia_nim",
    "nvidia_nim:": "nvidia_nim",
    "hf:": "huggingface",
    "huggingface:": "huggingface",
    "hugging-face:": "huggingface",
    "hugging_face:": "huggingface",
}


def add_model_client_args(parser: Any) -> None:
    parser.add_argument(
        "--model_provider",
        type=str,
        default=None,
        choices=["openai", "oa", "huggingface", "hf", "nvidia", "nim", "nvidia_nim", "nvidia-nim"],
    )
    parser.add_argument("--openai_api_key", type=str, default=None)
    parser.add_argument("--openai_base_url", type=str, default=None)
    parser.add_argument("--openai_timeout_s", type=float, default=None)
    parser.add_argument("--reasoning_effort", type=str, default=None, choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    parser.add_argument("--nim_api_key", type=str, default=None)
    parser.add_argument("--nim_base_url", type=str, default=None)
    parser.add_argument("--nim_timeout_s", type=float, default=None)
    parser.add_argument("--nim_thinking", action="store_true")
    parser.add_argument("--nim_stream", action="store_true")
    parser.add_argument("--hf_backend", type=str, default=None, choices=["hub", "local"])
    parser.add_argument("--hf_provider", type=str, default=None)
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--hf_base_url", type=str, default=None)
    parser.add_argument("--hf_timeout_s", type=float, default=None)
    parser.add_argument("--hf_device", type=str, default=None)
    parser.add_argument("--hf_device_map", type=str, default=None)
    parser.add_argument("--hf_dtype", type=str, default=None)
    parser.add_argument("--hf_trust_remote_code", action="store_true")


def split_model_provider_prefix(model_name: str | None) -> tuple[str | None, str | None]:
    if model_name is None:
        return None, None
    stripped = model_name.strip()
    lowered = stripped.lower()
    for prefix, provider in _PREFIXES.items():
        if lowered.startswith(prefix):
            return provider, stripped[len(prefix) :]
    return None, stripped or None


def normalize_model_provider(provider: str | None, model_name: str | None = None) -> str:
    prefix_provider, _ = split_model_provider_prefix(model_name)
    raw = (provider or prefix_provider or "openai").strip().lower()
    if raw in _OPENAI_ALIASES:
        return "openai"
    if raw in _HF_ALIASES:
        return "huggingface"
    if raw in _NIM_ALIASES:
        return "nvidia_nim"
    raise ValueError(f"Unsupported model provider: {provider or prefix_provider}")


def _nim_extra_body(model_name: str, *, thinking: bool) -> dict[str, object] | None:
    lowered = model_name.lower()
    if thinking or "deepseek" in lowered:
        return {"chat_template_kwargs": {"thinking": bool(thinking)}}
    return None


def build_llm_client(
    *,
    model_name: str | None = None,
    provider: str | None = None,
    openai_api_key: str | None = None,
    openai_base_url: str | None = None,
    openai_timeout_s: float | None = None,
    reasoning_effort: str | None = None,
    nim_api_key: str | None = None,
    nim_base_url: str | None = None,
    nim_timeout_s: float | None = None,
    nim_thinking: bool = False,
    nim_stream: bool = False,
    hf_backend: str | None = None,
    hf_provider: str | None = None,
    hf_token: str | None = None,
    hf_base_url: str | None = None,
    hf_timeout_s: float | None = None,
    hf_device: str | int | None = None,
    hf_device_map: str | dict[str, object] | None = None,
    hf_dtype: str | None = None,
    hf_trust_remote_code: bool = False,
    **extra: Any,
) -> BaseLLMClient:
    prefix_provider, stripped_model = split_model_provider_prefix(model_name)
    resolved_provider = normalize_model_provider(provider or prefix_provider, model_name)

    if resolved_provider == "huggingface":
        return HuggingFaceClient(
            model_name=stripped_model,
            backend=hf_backend,
            provider=hf_provider,
            token=hf_token,
            base_url=hf_base_url,
            timeout_s=hf_timeout_s,
            device=hf_device,
            device_map=hf_device_map,
            dtype=hf_dtype,
            trust_remote_code=hf_trust_remote_code,
            **extra,
        )

    if resolved_provider == "nvidia_nim":
        api_key = nim_api_key or os.getenv("NVIDIA_NIM_API_KEY") or os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise RuntimeError("Missing NVIDIA_API_KEY or NVIDIA_NIM_API_KEY for NVIDIA NIM provider.")
        resolved_model = stripped_model or os.getenv("NVIDIA_NIM_MODEL") or _NIM_DEFAULT_MODEL
        return OpenAIClient(
            model_name=resolved_model,
            api_key=api_key,
            base_url=nim_base_url or os.getenv("NVIDIA_NIM_BASE_URL") or _NIM_BASE_URL,
            timeout_s=nim_timeout_s,
            extra_body=_nim_extra_body(resolved_model, thinking=bool(nim_thinking)),
            stream=bool(nim_stream),
        )

    return OpenAIClient(
        model_name=stripped_model,
        api_key=openai_api_key,
        base_url=openai_base_url,
        timeout_s=openai_timeout_s,
        reasoning_effort=reasoning_effort,
        async_batch=True,
    )
