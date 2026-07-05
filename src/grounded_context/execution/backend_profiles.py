"""CLI-to-runtime bridge for choosing the active generation backend."""

from __future__ import annotations

import argparse
import os

from grounded_context.config.runtime import RuntimeConfig, load_runtime_config


def _resolve_requested_provider(args: argparse.Namespace) -> str | None:
    if getattr(args, "azure_ai", False):
        return "azure"
    if getattr(args, "ollama", False):
        return "ollama"
    return None


def _validate_runtime_config(runtime_config: RuntimeConfig) -> None:
    if runtime_config.llm_provider != "azure":
        return
    _require_runtime_value(
        runtime_config.azure_openai_base_url,
        "AZURE_OPENAI_PROJECT_ENDPOINT or AZURE_OPENAI_BASE_URL must be set in the environment when using Azure AI.",
    )
    _require_runtime_value(
        runtime_config.azure_openai_api_key,
        "AZURE_OPENAI_API_KEY must be set in the environment when using Azure AI.",
    )


def _require_runtime_value(value: str | None, message: str) -> None:
    if not value:
        raise SystemExit(message)


def add_backend_profile_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the mutually exclusive backend-profile flags."""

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
    """Apply CLI backend overrides and return the resolved runtime config."""

    requested_provider = _resolve_requested_provider(args)
    if requested_provider is not None:
        os.environ["LLM_PROVIDER"] = requested_provider

    runtime_config = load_runtime_config()
    _validate_runtime_config(runtime_config)
    return runtime_config
