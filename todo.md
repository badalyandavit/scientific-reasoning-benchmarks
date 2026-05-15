# TODO

- [ ] Add an async OpenAI inference path for high-throughput runs.
  - [x] Use `AsyncOpenAI` with a shared `asyncio.Semaphore` to cap concurrent requests for OpenAI batch-capable runs.
  - [x] Keep the current synchronous Chat Completions/OpenAI-compatible path for NVIDIA NIM and other compatible providers.
  - Parallelize self-consistency samples under the same global concurrency limiter.

- [x] Simplify the default `summary.json` schema.
  - Keep reproducibility metadata, including `dataset_path`, `dataset_format`, and ideally a dataset fingerprint.
  - Keep global aggregate metrics, cost/latency/token summaries, and per-subject accuracy.
  - Make verbose diagnostic sections optional, including full PRF per-class tables, full `by_error_type` breakdowns, duplicated `ok`/`non_ok` buckets for already filtered datasets, and null `tools` blocks.
  - Ensure `scripts/eval/summarize_runs.py` and tests still support the compact schema.

- [ ] Remove unnecessary code and files.
  - Audit obsolete scripts, duplicate runtime paths, old output artifacts, stale caches, and unused helper modules.
  - Delete only after the supported benchmark commands and test suite still pass.



- [x] Make OpenAI-native tool calling the default wrapper for supported runtime strategies.
  - Default to tools on for OpenAI `zero_shot`, `least_to_most`, `debate`, and `self_consistency`.
  - Add a CLI toggle for no-tool controls.
  - Keep native retrieval off by default, with explicit `none`, `arxiv`, and `wikipedia` retrieval ablations.
  - Keep tool metrics aggregated across multi-call runtimes.

use these runtimes with gpt 5.4 nano (med)

without and with tools

zero shot
least to most
debate
self consistency

perhaps make so tool calling is natively wrapped?
