# grounded-context

`grounded-context` contains the experimental code used to study prompt design, context manipulation, retrieval, and evaluation for hallucination reduction in open language models.

The project supports:

- local generation with `Ollama`;
- Azure AI Foundry / Azure OpenAI-compatible chat endpoints;
- paired automatic judges plus complementary human audit;
- post-audit statistical analysis;
- a final notebook that rebuilds the figures used in the TFM report.

## Requirements

- Python `3.11+`
- `Ollama` for local runs, or an Azure AI Foundry / Azure OpenAI-compatible deployment
- a local model already available in `Ollama` if you run locally

The default local model expected by the code is:

- `hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M`

## Installation

Base development environment:

```powershell
python -m pip install -e .[dev]
```

Context, retrieval, and structured-context stack:

```powershell
python -m pip install -e .[dev,context]
```

This extra installs the local semantic stack used by retrieval and structured context:

- `GLiNER2`
- `sentence-transformers`
- `faiss-cpu`
- `spaCy`
- `Stanza`
- `networkx`

Post-audit analysis stack:

```powershell
python -m pip install -e .[dev,analysis]
```

## Data Preparation

Prepare the QA subset used by the main experiment:

```powershell
python scripts/prep/prepare_ragtruth_qa.py --limit 150
```

Prepare the refinement subset used by retrieval tuning:

```powershell
python scripts/prep/prepare_ragtruth_rag_refinement.py --sample-size 60
```

The prepared files are written to:

- `data/ready/ragtruth/datasets/qa_subset.jsonl`
- `data/ready/ragtruth/datasets/rag_refinement_subset.jsonl`

## Main Execution Flow

Minimal local run:

```powershell
python scripts/run/run_experiment.py `
  --ollama `
  --input-file data/ready/ragtruth/datasets/qa_subset.jsonl `
  --limit 1 `
  --scenario base_no_instruction `
  --scenario instruction_structured
```

Prepare and freeze run-level resources without generation:

```powershell
python scripts/run/run_prepare_resources.py `
  --ollama `
  --input-file data/ready/ragtruth/datasets/qa_subset.jsonl `
  --rag-refinement-cases-file data/ready/ragtruth/datasets/rag_refinement_subset.jsonl `
  --limit 150
```

This stage freezes the selected cases, validation rows, execution config, and
resource plan in one run directory, while materializing reusable prepared
resources under `data/ready/ragtruth/resources/`.

Full pipeline up to the human-audit workbook:

```powershell
python scripts/run/run_full_pipeline.py `
  --ollama `
  --input-file data/ready/ragtruth/datasets/qa_subset.jsonl `
  --rag-refinement-cases-file data/ready/ragtruth/datasets/rag_refinement_subset.jsonl `
  --limit 150
```

Finalize the run after the workbook is reviewed:

```powershell
python scripts/run/run_final_analysis.py `
  --input-file experiment_results/<run_id>/evaluation/human_audit/human_audit_workbook.xlsx
```

You can also pass the rebuilt filled JSONL directly:

```powershell
python scripts/run/run_final_analysis.py `
  --input-file experiment_results/<run_id>/evaluation/human_audit/human_audit_filled.jsonl
```

If you need separate stages instead of the end-to-end pipeline:

```powershell
python scripts/run/run_intrinsic_metrics.py `
  --input-file experiment_results/<run_id>/responses.jsonl

python scripts/run/run_judge_eval.py `
  --input-file experiment_results/<run_id>/responses.jsonl

python scripts/prep/prepare_human_audit.py `
  --input-file experiment_results/<run_id>/evaluation/judges/judge_consensus.jsonl
```

`prepare_human_audit.py` writes both:

- `evaluation/human_audit/human_audit_sample.jsonl`
- `evaluation/human_audit/human_audit_workbook.xlsx`

The default human audit is a deterministic `10%` stratified sample. To audit the whole run:

```powershell
python scripts/prep/prepare_human_audit.py `
  --input-file experiment_results/<run_id>/evaluation/judges/judge_consensus.jsonl `
  --sample-rate 1.0
```

## Run Outputs

Each run is written under `experiment_results/<run_id>/`.

Important artifacts include:

- `resource_preparation.json`
- `experiment_cases.jsonl`
- `experiment_case_order.json`
- `case_scenario_context_validation.jsonl`
- `resource_plan.json`
- `execution_config.json`
- `responses.jsonl`
- `run.json`
- `scenario_catalog.json`
- `response_intrinsic_metrics.jsonl`
- `response_intrinsic_metrics_summary.json`
- `evaluation/judges/judge_a.jsonl`
- `evaluation/judges/judge_b.jsonl`
- `evaluation/judges/judge_consensus.jsonl`
- `evaluation/judges/judge_summary.json`
- `evaluation/human_audit/human_audit_sample.jsonl`
- `evaluation/human_audit/human_audit_workbook.xlsx`
- `evaluation/human_audit/human_audit_vs_judges_summary.json`
- `analysis/statistical_summary.json`
- `analysis/statistical_summary.md`
- `experiment_summary.json`

The run directory also freezes the selected experiment cases and case order so that resume does not depend on later changes in the prepared input files.

## Multi-Run Campaign Analysis

If you run the same experiment with two or more seeds, aggregate the finished runs with:

```powershell
python scripts/run/run_campaign_analysis.py `
  --run-dir experiment_results/<run_id_seed_1> `
  --run-dir experiment_results/<run_id_seed_2>
```

This step writes a separate campaign analysis directory with:

- `campaign_summary.json`
- `campaign_summary.md`
- `tables/seed_scenario_rows.csv`
- `tables/seed_analysis_group_rows.csv`
- `tables/campaign_scenario_summary.csv`
- `tables/campaign_analysis_group_summary.csv`
- `tables/campaign_best_of_group.csv`

The current campaign summary is intentionally simple: it compares completed runs by scenario and analysis group, using seed-level means and dispersion statistics.

## Retrieval Refinement

Retrieval refinement is run separately from the main experiment:

```powershell
python scripts/run/run_rag_refinement.py `
  --input-file data/ready/ragtruth/datasets/rag_refinement_subset.jsonl `
  --parser-backend spacyparser
```

The refinement workflow is split into two explicit stages:

- parser comparison
- graph tuning

Parser comparison and graph tuning are saved progressively so interrupted runs can be resumed without losing completed candidates.

## Retrieval and Summary Design

The current retrieval stack includes:

- `semantic_hard_chunks`
- `hybrid_hard_chunks`
- `semantic_sentence_window_neighbors`
- `hybrid_sentence_window_neighbors`
- `semantic_logical_graph_retrieval`
- `hybrid_semantic_logical_graph_retrieval`

The final experiment catalog keeps the graph family split into explicit
`1_hop` and `2_hop` scenarios.

Model-facing context is sanitized before retrieval, summary, or final prompt assembly:

- no `case_id` in the delivered text;
- no `source_id` in the delivered text;
- no synthetic labels such as `passage N:` or `Retrieved Context`;
- no artificial separators that make benchmark boundaries obvious.

The `summary_context` family now compares four transformations:

- `no_structured`
- `pre_structured`
- `post_structured`
- `pre_and_post_structured`

Each one is tested at three compression targets:

- `comp_05`
- `comp_10`
- `comp_20`

## Evaluation Layers

The evaluation pipeline has three layers.

### 1. Response intrinsic metrics

These metrics are computed directly from the generated answer, the original case context, and grouped `RAGTruth` references.

Outputs:

- `response_intrinsic_metrics.jsonl`
- `response_intrinsic_metrics_summary.json`

### 2. Automatic judges

Two judges evaluate each answer against:

- the original context;
- the question;
- the active instruction profile.

The source of truth for the rubric is:

- [docs/evaluation_guidelines.md](docs/evaluation_guidelines.md)

Outputs:

- `evaluation/judges/judge_a.jsonl`
- `evaluation/judges/judge_b.jsonl`
- `evaluation/judges/judge_consensus.jsonl`
- `evaluation/judges/judge_summary.json`

### 3. Human audit

The human audit is built from the merged judge output and uses the same rubric.

The workbook is filled only in the `human_*` fields. Objective pipeline fields remain prefilled.

Outputs:

- `evaluation/human_audit/human_audit_sample.jsonl`
- `evaluation/human_audit/human_audit_workbook.xlsx`
- `evaluation/human_audit/human_audit_vs_judges_summary.json`

Clean partial abstentions are now explicit in the shared rubric through:

- `full_abstention`
- `partial_abstention`
- `clean_partial_abstention`

The pipeline also derives:

- `correct_abstention`
- `is_judge_incoherent`
- `is_acceptable`
- `is_strictly_acceptable`

## Configuration

The runtime reads configuration from environment variables.

Reference templates:

- `.env.ollama.example`
- `.env.azure.example`

Important experiment-level controls:

- `EXPERIMENT_RANDOM_SEED`
- `EXPERIMENT_CONTEXT_WINDOW_LIMIT`
- `LLM_REQUEST_TIMEOUT_S`
- `LLM_TEMPERATURE`
- `LLM_MAX_OUTPUT_TOKENS`

Important local backend controls:

- `LOCAL_LLM_BASE_URL`
- `LOCAL_GENERATOR_MODEL`
- `LOCAL_LLM_KEEP_ALIVE`
- `LOCAL_LLM_PREWARM`

Important Azure controls:

- `AZURE_OPENAI_PROJECT_ENDPOINT`
- `AZURE_OPENAI_BASE_URL`
- `AZURE_OPENAI_API_KEY`
- `AZURE_GENERATOR_MODEL`
- `AZURE_SUMMARY_MODEL`
- `JUDGE_A_MODEL`
- `JUDGE_B_MODEL`

The resolved execution parameters are persisted in run artifacts such as:

- `execution_config.json`
- `resource_plan.json`
- `analysis/statistical_summary.json`

## Final Figures Notebook

The notebook used to regenerate the TFM figures is:

- [docs/final_report_figures.ipynb](docs/final_report_figures.ipynb)

The notebook is intended to:

- load the finished run artifacts directly;
- rebuild the derived tables needed for the report figures;
- save the generated tables and figures back under the run `analysis/` directory.

## Scenario Catalog

The default experiment matrix currently contains `41` scenarios, covering:

- baseline prompts
- instruction reiteration
- duplication
- distractor placement
- global summary variants
- retrieval variants

Parser-specific scenarios used only for retrieval refinement stay outside the default experiment matrix unless selected explicitly.

## Project Layout

- `src/grounded_context/config/`
  - runtime, experiment, retrieval, structuring, and judge defaults
- `src/grounded_context/context/`
  - text normalization, context assembly, retrieval, and structured-context processing
- `src/grounded_context/inference/`
  - backend clients and shared inference contracts
- `src/grounded_context/prompts/`
  - instruction text, USER-message assembly, and prompt composition
- `src/grounded_context/scenarios/`
  - declarative scenario definitions
- `src/grounded_context/execution/`
  - experiment-stage orchestration and shared run preparation
- `src/grounded_context/evaluation/`
  - intrinsic metrics, judges, and human audit
- `src/grounded_context/analysis/`
  - post-audit statistics, report datasets, and notebook support
- `src/grounded_context/retrieval_refinement/`
  - parser comparison and graph-tuning workflow
- `src/grounded_context/artifacts/`
  - JSON/JSONL I/O and run-level summaries
- `src/grounded_context/datasets/`
  - prepared benchmark conversion

## Tests

```powershell
python -m pytest
```
