import argparse

from grounded_context.runtime.cli_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
    resolve_default_judge_models,
    resolve_named_override,
)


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
        assert "AZURE_OPENAI_PROJECT_ENDPOINT" in str(exc) or "AZURE_OPENAI_BASE_URL" in str(exc)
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
    assert ollama_models == ("llama3.1:8b", "gemma2:9b")

    monkeypatch.setenv("JUDGE_A_MODEL", "env-judge-a")
    assert resolve_named_override(None, "JUDGE_A_MODEL", "fallback") == "env-judge-a"
    assert resolve_named_override("cli-judge-a", "JUDGE_A_MODEL", "fallback") == "cli-judge-a"

