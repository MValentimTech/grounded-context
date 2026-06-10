"""Small helpers for selecting runtime backend profiles from CLI flags."""

from __future__ import annotations

import argparse
import os

from grounded_context.evaluation.judge_prompt_config import (
    DEFAULT_AZURE_JUDGE_A_MODEL,
    DEFAULT_AZURE_JUDGE_B_MODEL,
    DEFAULT_JUDGE_A_MODEL,
    DEFAULT_JUDGE_B_MODEL,
)
from grounded_context.runtime.config import RuntimeConfig, load_runtime_config


def add_backend_profile_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--azure-ai",
        action="store_true",
        help=(
            "Use the built-in Azure AI profile defaults. "
            "Set AZURE_OPENAI_PROJECT_ENDPOINT (or AZURE_OPENAI_BASE_URL) and "
            "AZURE_OPENAI_API_KEY in the environment, plus optional model overrides."
        ),
    )
    group.add_argument(
        "--ollama",
        action="store_true",
        help="Use the built-in local Ollama profile defaults.",
    )


def apply_backend_profile(args: argparse.Namespace) -> RuntimeConfig:
    if getattr(args, "azure_ai", False):
        os.environ["LLM_PROVIDER"] = "azure"
    elif getattr(args, "ollama", False):
        os.environ["LLM_PROVIDER"] = "ollama"

    runtime_config = load_runtime_config()
    if runtime_config.llm_provider == "azure" and not runtime_config.azure_openai_base_url:
        raise SystemExit(
            "AZURE_OPENAI_PROJECT_ENDPOINT or AZURE_OPENAI_BASE_URL must be set in the environment when using Azure AI."
        )
    if runtime_config.llm_provider == "azure" and not runtime_config.azure_openai_api_key:
        raise SystemExit("AZURE_OPENAI_API_KEY must be set in the environment when using Azure AI.")
    return runtime_config


def resolve_default_judge_models(provider: str) -> tuple[str, str]:
    if provider == "azure":
        return DEFAULT_AZURE_JUDGE_A_MODEL, DEFAULT_AZURE_JUDGE_B_MODEL
    return DEFAULT_JUDGE_A_MODEL, DEFAULT_JUDGE_B_MODEL


def resolve_named_override(value: str | None, env_name: str, default: str) -> str:
    raw_value = value or os.getenv(env_name) or default
    return raw_value.strip()

