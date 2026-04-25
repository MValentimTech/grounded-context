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
  --variant base `
  --variant structured `
  --variant structured_reiterated
```

Prepare a small `RAGTruth` QA subset from the official files:

```powershell
python scripts/prepare_ragtruth_qa.py --limit 25
```

Run the prompt comparison block on the prepared subset:

```powershell
python scripts/run_prompt_ablation.py --input-file data/ready/ragtruth/qa_subset.jsonl --limit 5
```

By default each run is written under `results/prompt_ablation/<timestamp>/`.

Create a review file from one run:

```powershell
python scripts/prepare_review_file.py --input-file results/prompt_ablation/<timestamp>/responses.jsonl
```

Summarize the review labels:

```powershell
python scripts/summarize_review.py --input-file results/prompt_ablation/<timestamp>/review.jsonl
```

## Configuration

The runtime uses environment variables for the local model setup:

- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `OLLAMA_REQUEST_TIMEOUT_S`
- `OLLAMA_TEMPERATURE`
- `OLLAMA_NUM_PREDICT`
- `OLLAMA_DISABLE_THINKING`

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

The prepared subset is an input dataset for local runs. It does not score generated answers.

## Prompt variants

The current comparison block includes:

- `base`
- `structured`
- `structured_reiterated`
- `full_duplication`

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
  results/
    prompt_ablation/
  scripts/
  src/
    grounded_context/
  tests/
```
