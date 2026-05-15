# Scientific Reasoning Benchmarks

This is the merged root-level repository for OpenAI-centric MMLU-Redux evaluation. The main workflow is to run and compare OpenAI model strategies on MMLU-Redux, especially no-tool baselines versus native OpenAI tool-calling variants.

The active code now lives in the root `src/` tree. It combines the benchmark/eval/retrieval/orchestration shell with the reusable benchmark normalization, scoring, cache, pricing, and deterministic-tool infrastructure that was pulled in during the merge.

Other benchmark adapters, reports, and retained artifacts are included because they may help with cross-dataset checks, but they are secondary. Hugging Face, NVIDIA NIM, retrieval, and HLE/JSONL flows are comparison surfaces around the main OpenAI MMLU-Redux testing path.

## Primary Focus

- OpenAI-based MMLU-Redux runs.
- No-tool control runs and native OpenAI tool-calling runs.
- Strategy comparisons across `zero_shot`, `self_consistency`, `least_to_most`, `debate`, `react`, `tool_calling`, retrieval, and retrieval-verify variants.
- Offline metric validation for completed MMLU-Redux runs, including accuracy, subject macro accuracy, macro F1, weighted F1, balanced accuracy, and parse rate.

## Additional Benchmark Surfaces

- Built-in task adapters:
  - `mmlu_redux`
  - `gpqa`
- JSONL-backed tasks:
  - `jsonl` for generic normalized JSONL benchmarks
  - `hle` for Humanity's Last Exam style JSONL files
- Mixed benchmark shapes:
  - multiple-choice
  - short-answer / open-ended closed-form answers
  - media-bearing examples through multimodal user content blocks

## Layout

- `src/benchmark_support/`: shared benchmark types, prompt formatting, loaders, scoring, judge support, and pricing
- `src/benchmarks/`: dataset adapters and benchmark registry only (`mmlu_redux`, `gpqa`, `jsonl`, `hle`)
- `src/eval/`: evaluation runners, per-runtime ablation modules, analysis, experiment sweeps
- `src/orchestration/`: agent/retrieval/tool orchestration and deterministic tools
- `src/retrieval/`: Wikipedia / Scholar / ArXiv retrieval stack
- `scripts/eval_protocols/`: canonical evaluation protocol builders (`zero_shot`, `self_consistency`, `react`, `retrieval`, `retrieval_verify`, `reasoning_fallback`, `debate`)
- `configs/`: one runtime ablation config plus token pricing config
- `scripts/dataset/`: dataset preparation helpers

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Environment:

```bash
OPENAI_API_KEY=...
NVIDIA_API_KEY=...
HF_TOKEN=...
WIKIMEDIA_USER_AGENT=...
SERPAPI_API_KEY=...
DATASET_CACHE_DIR=.cache/datasets
DOCUMENT_CACHE_PATH=.cache/documents.jsonl
HLE_DATASET_PATH=/path/to/hle.jsonl
```

`OPENAI_API_KEY` is the main credential for the default workflows. `NVIDIA_API_KEY` is optional and only needed for NVIDIA NIM runs. `HF_TOKEN` is optional unless you are downloading or running gated Hugging Face resources. `SERPAPI_API_KEY` and `WIKIMEDIA_USER_AGENT` are optional and only needed for retrieval conditions that use SerpAPI or Wikipedia.

## Primary OpenAI MMLU-Redux Runs

MMLU-Redux:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --strategy zero_shot \
  --max_workers 8 \
  --out_dir outputs/mmlu_redux_zero_shot \
  --model gpt-4.1-mini
```

For OpenAI models, runtime strategies expose native Chat Completions tools by default. The default native tool set is ordered as calculator, Python, then deterministic text/math/science helpers. Retrieval is off by default; add `--tool_retrieval_source arxiv` or `--tool_retrieval_source wikipedia` only for explicit retrieval ablations.

Use `--no_tools` for the primary no-tool MMLU-Redux control condition:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --strategy zero_shot \
  --no_tools \
  --max_workers 8 \
  --out_dir outputs/mmlu_redux_zero_shot_no_tools \
  --model gpt-4.1-mini
```

The usual OpenAI MMLU-Redux comparison is:

- no-tool zero-shot baseline
- native-tool zero-shot run
- no-tool and native-tool variants for `self_consistency`, `least_to_most`, and `debate`
- retrieval-enabled OpenAI runs only when explicitly testing retrieval

Local MMLU-Redux subset:

```bash
python scripts/dataset/download_mmlu_redux_dataset.py \
  --dataset-id edinburgh-dawg/mmlu-redux-2.0 \
  --configs all \
  --split test \
  --output data/mmlu_redux_test_5_per_subject.jsonl \
  --limit-per-config 5 \
  --cache-dir .cache/datasets \
  --overwrite

python -m src.eval.run \
  --task jsonl \
  --dataset_path data/mmlu_redux_test_5_per_subject.jsonl \
  --dataset_format mmlu_redux \
  --strategy zero_shot \
  --out_dir outputs/mmlu_redux_5_per_subject_zero_shot \
  --model gpt-4.1-mini
```

## Secondary Runs

GPQA:

```bash
python -m src.eval.run --task gpqa --out_dir outputs/gpqa --model gpt-4.1-mini
```

HLE JSONL:

```bash
python -m src.eval.run --task hle --dataset_path data/hle.jsonl --out_dir outputs/hle --model gpt-4.1-mini
```

HLE ablation sweep:

```bash
python -m src.eval.experiments \
  --task hle \
  --dataset_path data/hle.jsonl \
  --out_root outputs/ablations_hle \
  --ablation_config configs/ablations.json \
  --max_workers 8 \
  --model gpt-4.1-mini
```

HuggingFace Hub model:

```bash
python -m src.eval.run \
  --task hle \
  --dataset_path data/hle.jsonl \
  --out_dir outputs/hle_hf \
  --model hf:Qwen/Qwen2.5-7B-Instruct \
  --strategy zero_shot
```

NVIDIA NIM model:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --out_dir outputs/mmlu_nim_zero_shot \
  --model nim:deepseek-ai/deepseek-v4-pro \
  --strategy zero_shot \
  --max_tokens 16384 \
  --temperature 1 \
  --top_p 0.95
```

NVIDIA NIM model ids and benchmark-oriented presets are tracked in `configs/nvidia_nim_models.json`.

Local HuggingFace model:

```bash
pip install -e '.[hf-local]'
python -m src.eval.run \
  --task mmlu_redux \
  --out_dir outputs/mmlu_hf_local \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --model_provider huggingface \
  --hf_backend local \
  --strategy zero_shot
```

Generic JSONL benchmark:

```bash
python -m src.eval.run \
  --task jsonl \
  --dataset_path data/custom_benchmark.jsonl \
  --dataset_format auto \
  --out_dir outputs/custom \
  --model gpt-4.1-mini
```

Agentic retrieval run:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --strategy retrieval \
  --max_workers 8 \
  --out_dir outputs/mmlu_redux_retrieval \
  --model gpt-4.1-mini
```

Least-to-most prompting run:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --strategy least_to_most \
  --least_to_most_max_subproblems 5 \
  --max_workers 8 \
  --out_dir outputs/mmlu_redux_least_to_most \
  --model gpt-4.1-mini
```

This `least_to_most` runtime implements the two-stage protocol from Zhou et al.: first decompose the original problem into an ordered list of simpler subproblems, then solve those subproblems in sequence with previous answers included as context before making the final answer call.

By default, OpenAI runs expose native tools inside each least-to-most model call. Use `--no_tools` to run the same least-to-most protocol without tool exposure.

ReAct run:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --strategy react \
  --react_steps 4 \
  --tool_call_budget 4 \
  --max_workers 4 \
  --out_dir outputs/mmlu_redux_react \
  --model gpt-4.1-mini
```

This `react` runtime follows the core ReAct loop from Yao et al. with an implementation adaptation: actions are emitted as JSON for deterministic parsing instead of free-form `Thought:` / `Action:` text. The loop still alternates thought, action, observation, and final answer. Available actions include retrieval, Python, arithmetic/number-theory tools, biology/genetics tools (`codon_translate`, `mendelian_cross`), chemistry tools (`periodic_table_lookup`, `molecular_weight`), logic/statistics/physics helpers (`truth_table`, `statistics_summary`, `unit_convert`), and text/set/JSON tools (`regex_extract`, `count_substring`, `set_compare`, `json_query`).

OpenAI-native tool-calling run:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --strategy tool_calling \
  --tool_calling_steps 4 \
  --tool_call_budget 4 \
  --max_workers 4 \
  --out_dir outputs/mmlu_redux_tool_calling \
  --model gpt-4.1-mini
```

This `tool_calling` runtime uses Chat Completions tool syntax (`tools`, `tool_choice`, assistant `tool_calls`, and `role: "tool"` results) instead of prompt-parsed JSON actions. The same native wrapper is also applied by default to OpenAI `zero_shot`, `self_consistency`, `least_to_most`, and `debate` runs. It exposes retrieval, Python, and deterministic benchmark tools as callable functions.

The native default does not expose retrieval. Use separate output directories for retrieval conditions:

```bash
python -m src.eval.run \
  --task mmlu_redux \
  --strategy zero_shot \
  --tool_retrieval_source arxiv \
  --tool_calling_steps 1 \
  --tool_call_budget 1 \
  --max_workers 8 \
  --out_dir outputs/mmlu_redux_zero_shot_tools_arxiv \
  --model gpt-4.1-mini
```

## Metric Validation

The primary reported metric is exact multiple-choice accuracy: a prediction is correct only when the parsed option label matches the gold option label. This is appropriate for MMLU-Redux because each item has exactly one correct answer and all strategies are evaluated on the same OK-filtered test set.

To validate that aggregate accuracy is not hiding distribution effects, the project also reports offline multiclass metrics from saved `predictions.jsonl` files:

- Subject macro accuracy: mean accuracy over subjects, giving every subject equal weight.
- Macro F1: mean answer-label F1 over A/B/C/D, giving each class equal weight.
- Balanced accuracy: mean answer-label recall over A/B/C/D.
- Weighted F1: support-weighted answer-label F1, matching the empirical answer-label distribution.

These are quality metrics, not latency or cost metrics. They are computed after inference and do not require rerunning model calls:

```bash
python -m src.eval.classification_metrics \
  --dataset_path data/mmlu_redux_test_ok.jsonl \
  --predictions outputs/mmlu_redux_ok_no_tools_gpt_4p1mini outputs/mmlu_redux_ok_tools_gpt_4p1mini \
  --out_dir reports/mmlu_redux_ok_metrics
```

For `data/mmlu_redux_test_ok.jsonl`, the OK-filtered dataset has 5,330 examples across 57 subjects. Subject counts range from 43 to 100 examples, with median 97, mean 93.51, and max/min ratio 2.33. This supports accuracy as a reasonable primary metric while motivating subject macro accuracy as an equal-subject check.

| Subject | n | Subject | n | Subject | n |
|---|---:|---|---:|---|---:|
| abstract_algebra | 89 | anatomy | 99 | astronomy | 94 |
| business_ethics | 85 | clinical_knowledge | 99 | college_biology | 98 |
| college_chemistry | 75 | college_computer_science | 97 | college_mathematics | 99 |
| college_medicine | 87 | college_physics | 100 | computer_security | 97 |
| conceptual_physics | 92 | econometrics | 97 | electrical_engineering | 98 |
| elementary_mathematics | 97 | formal_logic | 87 | global_facts | 88 |
| high_school_biology | 95 | high_school_chemistry | 99 | high_school_computer_science | 100 |
| high_school_european_history | 91 | high_school_geography | 100 | high_school_government_and_politics | 100 |
| high_school_macroeconomics | 97 | high_school_mathematics | 100 | high_school_microeconomics | 98 |
| high_school_physics | 97 | high_school_psychology | 96 | high_school_statistics | 98 |
| high_school_us_history | 100 | high_school_world_history | 99 | human_aging | 87 |
| human_sexuality | 81 | international_law | 95 | jurisprudence | 99 |
| logical_fallacies | 74 | machine_learning | 89 | management | 99 |
| marketing | 96 | medical_genetics | 100 | miscellaneous | 90 |
| moral_disputes | 96 | moral_scenarios | 97 | nutrition | 97 |
| philosophy | 89 | prehistory | 100 | professional_accounting | 92 |
| professional_law | 82 | professional_medicine | 99 | professional_psychology | 96 |
| public_relations | 91 | security_studies | 94 | sociology | 98 |
| us_foreign_policy | 99 | virology | 43 | world_religions | 99 |

The answer-label distribution is also reasonably balanced but not perfectly uniform: A=1,200, B=1,296, C=1,365, D=1,469. Macro F1 and balanced accuracy are therefore included to check that performance is not driven only by the most common answer labels.

Current offline metrics for completed GPT-4.1-mini MMLU-Redux OK runs:

| Run | Accuracy | Subject Macro Acc. | Macro F1 | Weighted F1 | Balanced Acc. | Parse Rate |
|---|---:|---:|---:|---:|---:|---:|
| no-tools debate | 87.49% | 87.47% | 87.46% | 87.54% | 87.49% | 99.91% |
| no-tools least-to-most | 88.84% | 88.75% | 88.82% | 88.89% | 88.83% | 99.91% |
| no-tools self-consistency | 83.96% | 83.95% | 84.03% | 84.11% | 83.94% | 99.66% |
| no-tools zero-shot | 84.03% | 84.01% | 84.19% | 84.26% | 84.04% | 99.49% |
| tools debate | 84.37% | 84.30% | 84.32% | 84.39% | 84.41% | 100.00% |
| tools least-to-most | 85.31% | 85.28% | 85.27% | 85.31% | 85.35% | 100.00% |
| tools self-consistency | 84.56% | 84.53% | 84.48% | 84.56% | 84.56% | 100.00% |
| tools zero-shot | 84.41% | 84.40% | 84.31% | 84.41% | 84.40% | 100.00% |

The full generated report, including subject shares, answer-label balance, per-class metrics, and confusion matrices, is written to `reports/mmlu_redux_ok_metrics/classification_metrics.json` and `reports/mmlu_redux_ok_metrics/classification_metrics.md`.

Ablation sweep:

```bash
python -m src.eval.experiments \
  --task mmlu_redux \
  --out_root outputs/ablations_mmlu \
  --ablation_config configs/ablations.json \
  --max_workers 8 \
  --model gpt-4.1-mini
```

## Notes

- The root repo is now the intended execution surface.
- The old subrepositories are reduced to retained-fragment directories; the merged implementation is the root-level one.
- `src/benchmark_support/` owns common benchmark objects; `src/benchmarks/` should stay thin and dataset-specific.
- Canonical ablation runtimes are `zero_shot`, `self_consistency`, `least_to_most`, `react`, `tool_calling`, `retrieval`, `retrieval_verify`, `reasoning_fallback`, and `debate`.
- Runtime protocol implementations live under `scripts/eval_protocols/`; each experiment run gets its own tqdm progress label like `retrieval:mmlu_redux:test`.
- `--max_workers` parallelizes evaluation across examples, so zero-shot or tool-augmented runs can fan out over multiple questions at once.
- `--no_tools` disables native OpenAI tool exposure and tool runtimes when you need no-tool control runs.
- `--tool_retrieval_source none|arxiv|wikipedia` controls whether retrieval is exposed inside native OpenAI tools; the default is `none`.
