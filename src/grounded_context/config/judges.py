"""Default judge-model selections and per-judge runtime settings."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_LOCAL_JUDGE_A_MODEL = "llama3.1:8b"
DEFAULT_LOCAL_JUDGE_B_MODEL = "qwen2.5:7b-instruct"
DEFAULT_AZURE_JUDGE_A_MODEL = "grok-4-1-fast-reasoning"
DEFAULT_AZURE_JUDGE_B_MODEL = "DeepSeek-V4-Flash"
DEFAULT_JUDGE_OUTPUT_TOKENS = 128
DEFAULT_JUDGE_TIMEOUT_S = 180

_DEFAULT_JUDGE_MODELS_BY_PROVIDER = {
    "azure": (DEFAULT_AZURE_JUDGE_A_MODEL, DEFAULT_AZURE_JUDGE_B_MODEL),
    "ollama": (DEFAULT_LOCAL_JUDGE_A_MODEL, DEFAULT_LOCAL_JUDGE_B_MODEL),
}


@dataclass(frozen=True)
class JudgeConfig:
    """Execution parameters for one judge model."""

    judge_name: str
    model: str
    temperature: float = 0.0
    num_predict: int = DEFAULT_JUDGE_OUTPUT_TOKENS
    timeout_s: int = DEFAULT_JUDGE_TIMEOUT_S


def resolve_default_judge_models(provider: str) -> tuple[str, str]:
    """Return the default pair of judge models for one provider."""

    return _DEFAULT_JUDGE_MODELS_BY_PROVIDER.get(
        provider,
        _DEFAULT_JUDGE_MODELS_BY_PROVIDER["ollama"],
    )


def resolve_judge_model_override(
    cli_value: str | None,
    env_name: str,
    default: str,
) -> str:
    """Resolve one judge model name from CLI, environment, or default."""

    raw_value = cli_value or os.getenv(env_name) or default
    return raw_value.strip()
