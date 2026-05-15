from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

WIKIMEDIA_USER_AGENT = os.environ.get("WIKIMEDIA_USER_AGENT")

DATASET_CACHE_DIR = os.environ.get("DATASET_CACHE_DIR", ".cache/datasets")

SERPAPI_API_KEY = os.environ.get("SERPAPI_API_KEY")

DOCUMENT_CACHE_PATH = os.environ.get("DOCUMENT_CACHE_PATH", ".cache/documents.jsonl")
