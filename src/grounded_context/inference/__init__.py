"""Inference backends and shared client factory."""

from grounded_context.inference.azure_client import AzureOpenAIClient
from grounded_context.inference.common import (
    ChatClient,
    ChatResult,
    InferenceError,
    ModelInfo,
)
from grounded_context.inference.factory import build_chat_client
from grounded_context.inference.ollama_client import OllamaClient

__all__ = [
    "AzureOpenAIClient",
    "ChatClient",
    "ChatResult",
    "InferenceError",
    "ModelInfo",
    "OllamaClient",
    "build_chat_client",
]

