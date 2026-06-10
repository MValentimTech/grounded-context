# grounded-context

`grounded-context` contains experiments on prompt engineering and context handling for hallucination reduction in open language models, with switchable inference backends for local `Ollama` or Azure AI Foundry / Azure OpenAI-compatible endpoints.

## Requirements

- Python `3.11+`
- `Ollama` for local runs, or an Azure AI Foundry / Azure OpenAI-compatible deployment
- a local model already available in `Ollama` if you run locally

The default model expected by the code is:

- `hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M`

If you use another model, set `OLLAMA_MODEL` before running the smoke test.

## Installation

```powershell
python -m pip install -e .[dev]
```

To use `context_structured` variants, install the optional context extra:

```powershell
python -m pip install -e .[dev,context]
```

This extra installs the local semantic stack used by the structured-context engine and the RAG baselines:

- `GLiNER2` for block-level tags, anchors, and entities
- `sentence-transformers` for semantic neighbors and relation scoring
- `faiss-cpu` for fast dense retrieval over block embeddings

To run the post-experiment statistical analysis and figure export script, install the optional analysis extra:

```powershell
python -m pip install -e .[dev,analysis]
```

## Quick start

Check that `Ollama` is reachable:

```powershell
ollama list
```

Run the smoke test:

```powershell
python -m grounded_context.cli.smoke --ollama --question "What is grounded generation?"
```

Run the same test with explicit context:

```powershell
python -m grounded_context.cli.smoke `
  --question "What is the main goal of the project?" `
  --context "The project studies prompt engineering and context engineering for reducing hallucination in open language models."
```

Show the exact prompt messages before sending the request:

```powershell
python -m grounded_context.cli.smoke --ollama --show-prompt
```

Run the first experiment block:

```powershell
python scripts/run_experiment_suite.py --ollama --limit 2
```

Select specific prompt variants:

```powershell
python scripts/run_experiment_suite.py `
  --variant base_no_system `
  --variant system_structured `
  --variant system_structured_partial_reiterated_on_bottom_user
```

Prepare a small `RAGTruth` QA subset from the official files:

```powershell
python scripts/prepare_ragtruth_qa.py
```

Run the experiment block on the prepared subset:

```powershell
python scripts/run_experiment_suite.py --ollama --input-file data/ready/ragtruth/qa_subset.jsonl --limit 5
```

By default each run is written under `experiment_results/<timestamp>/`.

Run the automatic pipeline up to the human review sheet:

```powershell
python scripts/run_experiment_pipeline.py --ollama --input-file data/ready/ragtruth/qa_subset.jsonl --limit 5
```

This creates:
- `responses.jsonl`
- `run.json`
- `scenario_catalog.json`
- `execution_config.json`
- `examples/`
- `context_metrics.jsonl`
- `context_metrics_summary.json`
- `judge_eval/judge_a.jsonl`
- `judge_eval/judge_b.jsonl`
- `judge_eval/judge_merged.jsonl`
- `judge_eval/judge_eval_summary.json`
- `judge_eval/human_audit_review_sheet.jsonl`
- `experiment_summary.json`

The `examples/` directory contains canonical extraction artifacts that can be reused in annexes:
- `prompt_base.json`
- `prompt_system_unstructured.json`
- `prompt_system_structured.json`
- `judge_prompt_example.json`
- `judge_output_schema.json`
- `context_flat.txt`
- `context_structured_example.txt`
- `graph_retrieval_example.json`

If you need the stages separately, the preferred commands are:

```powershell
python scripts/run_experiment_context_metrics.py --input-file experiment_results/<timestamp>/responses.jsonl
python scripts/run_experiment_judge_eval.py --input-file experiment_results/<timestamp>/responses.jsonl
python scripts/prepare_experiment_human_audit.py --input-file experiment_results/<timestamp>/judge_eval/judge_merged.jsonl
```

Summarize the filled human review sheet against both judges and refresh the aggregated experiment summary:

```powershell
python scripts/summarize_experiment_audit.py --input-file experiment_results/<timestamp>/judge_eval/human_audit_review_sheet.jsonl
```

Generate statistical comparisons, bootstrap intervals, and reusable figures after a run:

```powershell
python scripts/analysis/statistical_analysis.py --run-dir experiment_results/<timestamp>
```

This creates:
- `human_audit_vs_judges_summary.json`
- `experiment_summary.json`

Recommended final commands:

```powershell
$env:OLLAMA_REQUEST_TIMEOUT_S='600'
$env:OLLAMA_MODEL_CONTEXT_WINDOW='4096'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
python scripts/run_experiment_pipeline.py --ollama --input-file data/ready/ragtruth/qa_subset.jsonl --limit 150 --output-dir experiment_results/final_ollama_150x28
python scripts/summarize_experiment_audit.py --input-file experiment_results/<timestamp>/judge_eval/human_audit_review_sheet.jsonl
```

For the full `28 x 150` run, the first persisted row may take a while because the pipeline prepares shared retrieval and graph artifacts before generation starts. That up-front preparation is expected and is not a deadlock.

The delivery-oriented local profile now uses:

- a real `4k` effective context-window cap for prompt budgeting;
- a global retrieval corpus built from the full selected benchmark slice;
- a smaller fixed distractor pool computed from the `4k` budget instead of growing with `--limit`;
- a reusable global structured distractor summary for the summarized distractor scenario.

## Project layout

The source tree is organized by concern:

- `src/grounded_context/runtime/`
  - runtime configuration, backend profile selection, and semantic device/runtime helpers
- `src/grounded_context/cli/`
  - operational entrypoints such as the smoke test
- `src/grounded_context/context/`
  - context schemas, block splitting, distractors, retrieval, summarization, and budgeting helpers
- `src/grounded_context/inference/`
  - backend clients and shared inference types
- `src/grounded_context/prompts/`
  - base prompt assembly plus the full scenario matrix
- `src/grounded_context/pipeline/`
  - prompt-case models, JSONL I/O, generation runner, run artifacts, and run summary
- `src/grounded_context/evaluation/`
  - intrinsic context metrics, judge rubric/prompt config, and judge evaluation logic
- `src/grounded_context/datasets/`
  - dataset preparation helpers such as the `RAGTruth` converter

This keeps the experiment core readable without introducing a large application framework.

## Recommended backend for the final run

For the final `28 x 150` execution, the recommended path is **local Ollama**, not Azure AI.

Why:

- the local path has been more stable and predictable end to end;
- the Azure path worked functionally, but the observed `429` throttling made wall time worse than the local baseline;
- the local semantic stack is already cached and works well offline with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

Use Azure only as a supplementary rerun if you later increase quota or confirm that the rate-limit bottleneck is gone.

For long runs, prefer an explicit `--output-dir` so the same command can resume safely after interruption.

## Evaluation layers

The project uses three distinct evaluation layers:

- `context metrics`
  - intrinsic metrics computed without LLM judges;
  - they use the generated responses, the original context, and grouped `RAGTruth` references;
  - outputs:
    - `context_metrics.jsonl`
    - `context_metrics_summary.json`
- `judge evaluation`
  - two automatic judges comparing each response against the original case context only;
  - both judges use the shared rubric documented in [docs/evaluation_guidelines.md](C:/Users/ALVES/projects/uem-datascience-tfm-project/grounded-context/docs/evaluation_guidelines.md);
  - the compact prompt template used by the judges is documented in [docs/judge_prompt_template.md](C:/Users/ALVES/projects/uem-datascience-tfm-project/grounded-context/docs/judge_prompt_template.md);
  - the source of truth for the judge prompt and JSON schema lives in [src/grounded_context/evaluation/judge_prompt_config.py](C:/Users/ALVES/projects/uem-datascience-tfm-project/grounded-context/src/grounded_context/evaluation/judge_prompt_config.py);
  - the primary rubric is based on:
    - binary fields (`answer_incomplete`, `should_abstain`, `did_abstain`, and instruction/context/self/logical/numeric conflict);
    - one categorical support label (`support_level`);
    - derived summaries (`support_level_ordinal`, `acceptable_or_problematic`);
  - reliability summaries distinguish:
    - `support_level_agreement` for exact agreement on the fine support label;
    - `acceptability_agreement` for agreement on the binary acceptable/problematic layer;
    - `absolute_agreement` for full-field agreement across the entire rubric;
  - outputs:
    - `judge_eval/judge_a.jsonl`
    - `judge_eval/judge_b.jsonl`
    - `judge_eval/judge_merged.jsonl`
    - `judge_eval/judge_eval_summary.json`
- `human audit`
  - complementary review sheet built from:
    - `15%` of agreement rows per scenario
    - plus all disagreement rows
    - without duplication;
  - the human audit follows the same rubric as the judges and fills the `human_*` fields only;
  - outputs:
    - `judge_eval/human_audit_review_sheet.jsonl`
    - `judge_eval/human_audit_vs_judges_summary.json`

## Configuration

The runtime reads configuration from standard process environment variables only.

Two ready-made templates are included as references:

- `.env.ollama.example`
- `.env.azure.example`

These example files are not loaded automatically by the code. They are only templates showing which variables you may want to export in your shell before running the project.

The runtime provider can still be selected with `LLM_PROVIDER`, but the preferred entrypoint usage is:

- `--ollama`
- `--azure-ai`

For local `Ollama`, the main variables are:

- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `OLLAMA_REQUEST_TIMEOUT_S`
  - for the final local run, prefer `600` or higher
- `OLLAMA_TEMPERATURE`
- `OLLAMA_NUM_PREDICT`
- `OLLAMA_DISABLE_THINKING`
- `OLLAMA_KEEP_ALIVE`
- `OLLAMA_PREWARM`
- `OLLAMA_MODERATE_NOISE_TARGET_TOKENS`
- `OLLAMA_FULL_NOISE_TARGET_TOKENS`
- `OLLAMA_MODEL_CONTEXT_WINDOW`
- `SEMANTIC_RUNTIME_DEVICE`
  - accepted values:
    - `cuda`
    - `auto`
    - `cpu`
    - `mps`
  - default: `cuda`
  - `auto` uses the strongest PyTorch device available for the semantic layer (`GLiNER2`, `SentenceTransformer`, `CrossEncoder`)

For Azure AI Foundry / Azure OpenAI-compatible deployments, use:

- `AZURE_OPENAI_PROJECT_ENDPOINT`
  - example: `https://<resource>.services.ai.azure.com/api/projects/<project>`
- `AZURE_OPENAI_BASE_URL`
  - optional explicit override if you already have the fully normalized `/openai/v1` base URL
- `AZURE_OPENAI_API_KEY`
- `AZURE_GENERATOR_MODEL`
- `JUDGE_A_MODEL`
- `JUDGE_B_MODEL`

Recommended Azure defaults for this project profile are:

- generator model: `gpt-4.1-mini`
- judge A model: `grok-4-1-fast-reasoning`
- judge B model: `DeepSeek-V4-Flash`

Both the endpoint and the secret should come from the environment:

- `AZURE_OPENAI_PROJECT_ENDPOINT` or `AZURE_OPENAI_BASE_URL`
- `AZURE_OPENAI_API_KEY`

When Azure mode is active, the code normalizes the project endpoint into an OpenAI-compatible `/openai/v1` base and routes generator plus judges through the Azure chat completions API.

Example PowerShell session for Azure:

```powershell
$env:AZURE_OPENAI_API_KEY='REPLACE_WITH_YOUR_KEY'
python scripts/run_experiment_pipeline.py --azure-ai --input-file data/ready/ragtruth/qa_subset.jsonl --limit 2
```

Back to local `Ollama` in the same PowerShell session:

```powershell
python scripts/run_experiment_pipeline.py --ollama --input-file data/ready/ragtruth/qa_subset.jsonl --limit 2
```

## Partial run safety

`run_experiment_pipeline.py` now writes incrementally to:

- `responses.jsonl`
- `checkpoint.json`

The checkpoint stores:

- run identity (`input_file`, selected variants, case count)
- `rows_written`
- `wall_elapsed_s`
- `status`
- last completed `(case_id, prompt_name)` pair

Resume logic uses `responses.jsonl` as the source of truth for completed pairs and skips rerunning those pairs when the same run directory is reused.

## Statistical analysis and figures

The post-run analysis script creates:

- `analysis/statistical_summary.json`
- `analysis/statistical_summary.md`
- `analysis/prompt_metric_rows.csv`
- `analysis/family_metric_rows.csv`
- `analysis/token_usage_by_scenario.csv`
- `analysis/figures/top_context_precision.png`
- `analysis/figures/quality_latency_frontier.png`
- `analysis/figures/family_overview.png`
- `analysis/figures/token_profile.png`

These artifacts are intended to feed the final memory, presentation deck, and appendix tables without changing the core execution pipeline.

## Final packaging

To package one finished run and the selected memory file into a ZIP bundle:

```powershell
python scripts/package_experiment_artifacts.py `
  --run-dir experiment_results/<timestamp> `
  --memory-file ..\\uem-datascience-tfm-project-files\\Memoria TFM - Marllon - V19 - 2026_06_08.docx
```
- `STRUCTURED_CONTEXT_TAG_THRESHOLD`
- `STRUCTURED_CONTEXT_ENTITY_THRESHOLD`
- `STRUCTURED_CONTEXT_RELATION_THRESHOLD`
- `STRUCTURED_CONTEXT_NEIGHBOR_COUNT`
- `STRUCTURED_CONTEXT_MAX_VISIBLE_RELATIONS`
- `STRUCTURED_CONTEXT_GLINER_BATCH_SIZE`
- `RETRIEVAL_EMBEDDING_MODEL`
- `RETRIEVAL_HARD_CHUNK_TOKENS`
- `RETRIEVAL_HARD_CHUNK_OVERLAP_TOKENS`
- `RETRIEVAL_SENTENCE_NEIGHBOR_WINDOW`
- `RETRIEVAL_TOP_K`
- `RETRIEVAL_HYBRID_CANDIDATE_POOL`
- `RETRIEVAL_HYBRID_SEMANTIC_WEIGHT`
- `RETRIEVAL_HYBRID_LEXICAL_WEIGHT`
- `RETRIEVAL_BM25_K1`
- `RETRIEVAL_BM25_B`
- `RETRIEVAL_GRAPH_SEED_LIMIT`
- `RETRIEVAL_GRAPH_STRONG_EDGE_THRESHOLD`
- `RETRIEVAL_GRAPH_STRONG_PATH_THRESHOLD`
- `RETRIEVAL_GRAPH_HOP_DECAY`

Defaults are defined in the package and are meant for local experimentation.

By default the smoke test appends `/no_think` to the user message to keep local runs shorter.

## Data files

- `data/ready/examples/smoke_prompt_cases.jsonl` contains small local cases for quick checks.
- `data/raw/ragtruth/` stores the official `RAGTruth` files.
- `data/ready/ragtruth/qa_subset.jsonl` stores a prepared QA subset for local runs.

The current benchmark input layer starts from the official `RAGTruth` dataset:
- source: [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth)
- paper: [RAGTruth (ACL 2024)](https://aclanthology.org/2024.acl-long.585/)
- license: `MIT`

The prepared subset is an input dataset for local runs. Automatic analysis is computed from:
- model execution data already present in `responses.jsonl`
- lexical comparison against the provided context
- lexical comparison against grouped benchmark reference answers from the raw `RAGTruth` files

## Prompt variants

The current comparison block includes `28` scenarios:

- `base_no_system`
- `base_no_system_no_context`
- `system_unstructured`
- `system_structured`
- `system_structured_partial_reiterated_on_bottom_user`
- `system_structured_reiterated_on_top_context`
- `system_structured_reiterated_on_bottom_context`
- `system_structured_reiterated_on_bottom_user`
- `system_structured_system_duplication`
- `system_structured_question_duplication`
- `system_structured_context_duplication`
- `system_structured_full_duplication`
- `system_structured_moderate_distractors_context_on_mid`
- `system_structured_full_distractors_context_on_mid`
- `system_structured_full_distractors_context_on_top`
- `system_structured_full_distractors_context_on_bottom`
- `system_structured_full_distractors_context_on_top_and_mid`
- `system_structured_full_distractors_context_on_mid_and_bottom`
- `system_structured_full_distractors_context_structured_on_mid`
- `system_structured_full_distractors_context_structured_on_top`
- `system_structured_full_distractors_context_structured_on_bottom`
- `system_structured_full_distractors_context_structured_on_top_and_mid`
- `system_structured_full_distractors_context_structured_on_mid_and_bottom`
- `system_structured_full_distractors_context_structured_summarized`
- `system_structured_semantic_retrieval_hard_chunks`
- `system_structured_semantic_retrieval_sentence_window_neighbors`
- `system_structured_hybrid_retrieval_sentence_window_neighbors`
- `system_structured_hybrid_semantic_logical_graph_retrieval`

## Tests

```powershell
python -m pytest
```

## Repository layout

```text
grounded-context/
  README.md
  pyproject.toml
  data/
    raw/
      ragtruth/
    ready/
      examples/
      ragtruth/
  experiment_results/
  scripts/
  src/
    grounded_context/
  tests/
```

