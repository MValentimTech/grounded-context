# grounded-context

`grounded-context` contains local experiments on prompt engineering and context handling for hallucination reduction in open language models.

## Requirements

- Python `3.11+`
- `Ollama`
- a local model already available in `Ollama`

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

## Quick start

Check that `Ollama` is reachable:

```powershell
ollama list
```

Run the smoke test:

```powershell
python -m grounded_context.smoke --question "What is grounded generation?"
```

Run the same test with explicit context:

```powershell
python -m grounded_context.smoke `
  --question "What is the main goal of the project?" `
  --context "The project studies prompt engineering and context engineering for reducing hallucination in open language models."
```

Show the exact prompt messages before sending the request:

```powershell
python -m grounded_context.smoke --show-prompt
```

Run the first prompt comparison block:

```powershell
python scripts/run_prompt_ablation.py --limit 2
```

Select specific prompt variants:

```powershell
python scripts/run_prompt_ablation.py `
  --variant base_no_system `
  --variant system_structured `
  --variant system_structured_partial_reiterated_on_bottom_user
```

Prepare a small `RAGTruth` QA subset from the official files:

```powershell
python scripts/prepare_ragtruth_qa.py
```

Run the prompt comparison block on the prepared subset:

```powershell
python scripts/run_prompt_ablation.py --input-file data/ready/ragtruth/qa_subset.jsonl --limit 5
```

By default each run is written under `experiment_results/<timestamp>/`.

Compute automatic metrics from one run:

```powershell
python scripts/evaluate_run_auto.py --input-file experiment_results/<timestamp>/responses.jsonl
```

This creates:
- `auto_eval.jsonl` with per-row automatic metrics
- `auto_eval_summary.json` with aggregate metrics

Run two local judges over one experiment:

```powershell
python scripts/evaluate_run_judge.py --input-file experiment_results/<timestamp>/responses.jsonl
```

This creates a `judge_eval/` subdirectory with:
- `judge_a.jsonl`
- `judge_b.jsonl`
- `judge_merged.jsonl`
- `judge_eval_summary.json`

Prepare a human review sheet:

```powershell
python scripts/prepare_human_audit_sample.py --input-file experiment_results/<timestamp>/judge_eval/judge_merged.jsonl
```

This creates:
- `human_audit_review_sheet.jsonl`

Summarize the filled human review sheet against both judges:

```powershell
python scripts/summarize_human_judge_audit.py --input-file experiment_results/<timestamp>/judge_eval/human_audit_review_sheet.jsonl
```

This creates:
- `human_audit_vs_judges_summary.json`

## Configuration

The runtime uses environment variables for the local model setup:

- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `OLLAMA_REQUEST_TIMEOUT_S`
- `OLLAMA_TEMPERATURE`
- `OLLAMA_NUM_PREDICT`
- `OLLAMA_DISABLE_THINKING`
- `OLLAMA_MODERATE_NOISE_TARGET_TOKENS`
- `OLLAMA_FULL_NOISE_TARGET_TOKENS`
- `STRUCTURED_CONTEXT_GLINER_MODEL`
- `STRUCTURED_CONTEXT_EMBEDDING_MODEL`
- `STRUCTURED_CONTEXT_RELATION_MODEL`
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

The current comparison block includes:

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
- `system_structured_full_distractors_context_on_top_and_mid`
- `system_structured_full_distractors_context_structured_on_mid`
- `system_structured_full_distractors_context_structured_on_top_and_mid`
- `system_structured_full_distractors_context_on_mid_window_structured_summarized`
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
