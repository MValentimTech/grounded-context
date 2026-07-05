"""Instantiate the active inference backend client from runtime configuration."""

from __future__ import annotations

from grounded_context.config.runtime import RuntimeConfig, load_runtime_config
from grounded_context.inference.azure import AzureOpenAIClient
from grounded_context.inference.ollama import OllamaClient
from grounded_context.inference.shared import ChatClient, InferenceError


def build_chat_client(
    config: RuntimeConfig | None = None,
    *,
    provider: str | None = None,
    timeout_s: int | None = None,
) -> ChatClient:
    """Instantiate one backend client for the selected or explicit provider."""

    config = config or load_runtime_config()
    resolved_provider = provider or config.llm_provider
    effective_timeout_s = timeout_s or config.request_timeout_s

    if resolved_provider == "azure":
        if not config.azure_openai_api_key:
            raise InferenceError("AZURE_OPENAI_API_KEY must be set when using Azure AI.")
        if not config.azure_openai_base_url:
            raise InferenceError(
                "AZURE_OPENAI_BASE_URL or AZURE_OPENAI_PROJECT_ENDPOINT must be set when using Azure AI."
            )
        return AzureOpenAIClient(
            base_url=config.azure_openai_base_url,
            api_key=config.azure_openai_api_key,
            timeout_s=effective_timeout_s,
        )

    if resolved_provider == "ollama":
        return OllamaClient(
            base_url=config.local_llm_base_url,
            timeout_s=effective_timeout_s,
        )

    raise InferenceError(f"Unsupported inference provider: {resolved_provider!r}")
