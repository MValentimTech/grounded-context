"""Backend selection facade for inference clients."""

from __future__ import annotations

from grounded_context.inference.azure_client import AzureOpenAIClient
from grounded_context.inference.common import (
    ChatClient,
    ChatResult,
    InferenceError,
    ModelInfo,
)
from grounded_context.inference.ollama_client import OllamaClient
from grounded_context.runtime.config import RuntimeConfig, load_runtime_config


def build_chat_client(
    config: RuntimeConfig | None = None,
    *,
    timeout_s: int | None = None,
) -> ChatClient:
    config = config or load_runtime_config()
    effective_timeout_s = timeout_s or config.request_timeout_s
    if config.llm_provider == "azure":
        if not config.azure_openai_api_key:
            raise InferenceError("AZURE_OPENAI_API_KEY must be set when LLM_PROVIDER=azure.")
        return AzureOpenAIClient(
            base_url=config.llm_base_url,
            api_key=config.azure_openai_api_key,
            timeout_s=effective_timeout_s,
            api_version=config.azure_openai_api_version,
        )
    return OllamaClient(
        base_url=config.ollama_base_url,
        timeout_s=effective_timeout_s,
    )


__all__ = [
    "AzureOpenAIClient",
    "ChatClient",
    "ChatResult",
    "InferenceError",
    "ModelInfo",
    "OllamaClient",
    "build_chat_client",
]
