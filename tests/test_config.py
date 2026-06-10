from grounded_context.inference.azure_client import AzureOpenAIClient
from grounded_context.inference.factory import build_chat_client
from grounded_context.inference.ollama_client import OllamaClient
from grounded_context.pipeline.artifacts import resolve_run_paths
from grounded_context.runtime.config import load_runtime_config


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


def test_load_runtime_config_uses_delivery_focused_local_defaults(monkeypatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL_CONTEXT_WINDOW", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_PREDICT", raising=False)
    monkeypatch.delenv("OLLAMA_MODERATE_NOISE_TARGET_TOKENS", raising=False)
    monkeypatch.delenv("OLLAMA_FULL_NOISE_TARGET_TOKENS", raising=False)

    config = load_runtime_config()

    assert config.llm_provider == "ollama"
    assert config.model_context_window == 4096
    assert config.num_predict == 192
    assert config.moderate_noise_target_tokens == 1200
    assert config.full_noise_target_tokens == 2400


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
