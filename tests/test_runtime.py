import argparse

from grounded_context.inference.azure import AzureOpenAIClient
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.inference.ollama import OllamaClient
from grounded_context.artifacts.io import resolve_run_paths
from grounded_context.execution.backend_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
)
from grounded_context.config.judges import (
    resolve_default_judge_models,
    resolve_judge_model_override,
)
from grounded_context.config.experiment import load_experiment_config
from grounded_context.config.experiment import derive_experiment_seed
from grounded_context.config.experiment import resolve_analysis_bootstrap_seed
from grounded_context.config.experiment import resolve_audit_sample_seed
from grounded_context.config.experiment import resolve_experiment_case_selection_seed
from grounded_context.config.runtime import load_runtime_config


def test_load_runtime_config_normalizes_azure_project_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "azure")
    monkeypatch.setenv(
        "AZURE_OPENAI_PROJECT_ENDPOINT",
        "https://example.services.ai.azure.com/api/projects/demo-project",
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "secret")
    monkeypatch.setenv("AZURE_GENERATOR_MODEL", "gpt-4.1-mini")
    config = load_runtime_config()

    assert config.llm_provider == "azure"
    assert (
        config.azure_openai_base_url
        == "https://example.services.ai.azure.com/api/projects/demo-project/openai/v1"
    )
    assert config.generator_model == "gpt-4.1-mini"
    assert config.llm_keep_alive is None
    assert config.llm_prewarm is False


def test_build_chat_client_selects_provider(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    config = load_runtime_config()
    client = build_chat_client(config)
    assert isinstance(client, OllamaClient)

    monkeypatch.setenv("LLM_PROVIDER", "azure")
    monkeypatch.setenv(
        "AZURE_OPENAI_BASE_URL",
        "https://example.services.ai.azure.com/api/projects/demo-project/openai/v1",
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "secret")
    config = load_runtime_config()
    client = build_chat_client(config)
    assert isinstance(client, AzureOpenAIClient)
    summary_client = build_chat_client(config, provider="azure")
    assert isinstance(summary_client, AzureOpenAIClient)


def test_runtime_and_experiment_config_use_delivery_focused_local_defaults(
    monkeypatch,
) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("EXPERIMENT_CONTEXT_WINDOW_LIMIT", raising=False)
    monkeypatch.delenv("LLM_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.delenv("EXPERIMENT_MODERATE_NOISE_RATIO", raising=False)
    monkeypatch.delenv("EXPERIMENT_RANDOM_SEED", raising=False)
    monkeypatch.delenv("EXPERIMENT_CASE_SELECTION_SEED", raising=False)
    monkeypatch.delenv("EXPERIMENT_AUDIT_SAMPLE_RATE", raising=False)
    monkeypatch.delenv("EXPERIMENT_AUDIT_SAMPLE_SEED", raising=False)
    monkeypatch.delenv("EXPERIMENT_ANALYSIS_BOOTSTRAP_SEED", raising=False)

    runtime_config = load_runtime_config()
    experiment_config = load_experiment_config()

    assert runtime_config.llm_provider == "ollama"
    assert runtime_config.summary_execution_provider == "ollama"
    assert runtime_config.num_predict == 256
    assert runtime_config.summary_model == runtime_config.local_generator_model
    assert experiment_config.experiment_context_window_limit == 300000
    assert experiment_config.moderate_noise_ratio == 0.5
    assert experiment_config.prompt_safety_margin_tokens == 512
    assert experiment_config.experiment_random_seed == 20260630
    assert experiment_config.audit_sample_rate == 0.10
    assert experiment_config.experiment_case_selection_seed is None
    assert experiment_config.audit_sample_seed is None
    assert experiment_config.analysis_bootstrap_seed is None


def test_load_runtime_config_supports_dedicated_summary_runtime(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("SUMMARY_PROVIDER", "azure")
    monkeypatch.setenv(
        "AZURE_OPENAI_PROJECT_ENDPOINT",
        "https://example.services.ai.azure.com/api/projects/demo-project",
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "secret")

    runtime_config = load_runtime_config()

    assert runtime_config.summary_execution_provider == "azure"
    assert runtime_config.summary_model == "gpt-5.1-mini"
    assert (
        runtime_config.summary_base_url
        == "https://example.services.ai.azure.com/api/projects/demo-project/openai/v1"
    )
    assert runtime_config.summary_keep_alive is None
    assert runtime_config.summary_prewarm is False


def test_derive_experiment_seed_is_stable_and_namespaced() -> None:
    left = derive_experiment_seed(20260630, "distractor_sources", "case-1")
    right = derive_experiment_seed(20260630, "distractor_sources", "case-1")
    different_namespace = derive_experiment_seed(20260630, "human_audit")

    assert left == right
    assert left != different_namespace


def test_component_seeds_default_to_master_seed_derivation() -> None:
    experiment_config = load_experiment_config()

    assert resolve_experiment_case_selection_seed(experiment_config) == derive_experiment_seed(
        experiment_config.experiment_random_seed,
        "experiment_cases",
    )
    assert resolve_audit_sample_seed(experiment_config) == derive_experiment_seed(
        experiment_config.experiment_random_seed,
        "human_audit",
    )
    assert resolve_analysis_bootstrap_seed(experiment_config) == derive_experiment_seed(
        experiment_config.experiment_random_seed,
        "analysis_bootstrap",
    )


def test_component_seed_overrides_win_over_master_seed_derivation(monkeypatch) -> None:
    monkeypatch.setenv("EXPERIMENT_CASE_SELECTION_SEED", "101")
    monkeypatch.setenv("EXPERIMENT_AUDIT_SAMPLE_SEED", "202")
    monkeypatch.setenv("EXPERIMENT_ANALYSIS_BOOTSTRAP_SEED", "303")
    experiment_config = load_experiment_config()

    assert resolve_experiment_case_selection_seed(experiment_config) == 101
    assert resolve_audit_sample_seed(experiment_config) == 202
    assert resolve_analysis_bootstrap_seed(experiment_config) == 303
    assert resolve_audit_sample_seed(experiment_config, override_seed=404) == 404


def test_resolve_run_paths_nests_root_experiment_results_output_file() -> None:
    run_dir, output_path = resolve_run_paths(
        output_file="experiment_results/probe.jsonl"
    )

    assert str(run_dir).endswith("experiment_results\\probe")
    assert str(output_path).endswith("experiment_results\\probe\\probe.jsonl")


def test_resolve_run_paths_preserves_explicit_nested_output_file() -> None:
    run_dir, output_path = resolve_run_paths(
        output_file="experiment_results/custom_run/responses.jsonl"
    )

    assert str(run_dir).endswith("experiment_results\\custom_run")
    assert str(output_path).endswith("experiment_results\\custom_run\\responses.jsonl")


def test_apply_backend_profile_sets_azure_and_requires_key(monkeypatch) -> None:
    parser = argparse.ArgumentParser()
    add_backend_profile_arguments(parser)
    args = parser.parse_args(["--azure-ai"])

    monkeypatch.delenv("AZURE_OPENAI_PROJECT_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    try:
        apply_backend_profile(args)
    except SystemExit as exc:
        assert "AZURE_OPENAI_PROJECT_ENDPOINT" in str(
            exc
        ) or "AZURE_OPENAI_BASE_URL" in str(exc)
    else:
        raise AssertionError("Azure profile should require an API key.")

    monkeypatch.setenv(
        "AZURE_OPENAI_PROJECT_ENDPOINT",
        "https://example.services.ai.azure.com/api/projects/demo-project",
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "secret")
    config = apply_backend_profile(args)
    assert config.llm_provider == "azure"


def test_apply_backend_profile_sets_ollama(monkeypatch) -> None:
    parser = argparse.ArgumentParser()
    add_backend_profile_arguments(parser)
    args = parser.parse_args(["--ollama"])

    config = apply_backend_profile(args)
    assert config.llm_provider == "ollama"


def test_resolve_default_judge_models_and_overrides(monkeypatch) -> None:
    azure_models = resolve_default_judge_models("azure")
    assert azure_models == ("grok-4-1-fast-reasoning", "DeepSeek-V4-Flash")

    ollama_models = resolve_default_judge_models("ollama")
    assert ollama_models == ("llama3.1:8b", "qwen2.5:7b-instruct")

    monkeypatch.setenv("JUDGE_A_MODEL", "env-judge-a")
    assert (
        resolve_judge_model_override(None, "JUDGE_A_MODEL", "fallback")
        == "env-judge-a"
    )
    assert (
        resolve_judge_model_override("cli-judge-a", "JUDGE_A_MODEL", "fallback")
        == "cli-judge-a"
    )
