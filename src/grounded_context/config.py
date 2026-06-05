"""Runtime configuration for local model execution."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M"
DEFAULT_REQUEST_TIMEOUT_S = 120
DEFAULT_TEMPERATURE = 0.0
DEFAULT_NUM_PREDICT = 256
DEFAULT_DISABLE_THINKING = True
DEFAULT_MODERATE_NOISE_TARGET_TOKENS = 3000
DEFAULT_FULL_NOISE_TARGET_TOKENS = 32000
DEFAULT_MODEL_CONTEXT_WINDOW = 40960
DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS = 512


@dataclass(frozen=True)
class RuntimeConfig:
    """Simple configuration container for local inference."""

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    request_timeout_s: int = DEFAULT_REQUEST_TIMEOUT_S
    temperature: float = DEFAULT_TEMPERATURE
    num_predict: int = DEFAULT_NUM_PREDICT
    disable_thinking: bool = DEFAULT_DISABLE_THINKING
    moderate_noise_target_tokens: int = DEFAULT_MODERATE_NOISE_TARGET_TOKENS
    full_noise_target_tokens: int = DEFAULT_FULL_NOISE_TARGET_TOKENS
    model_context_window: int = DEFAULT_MODEL_CONTEXT_WINDOW
    prompt_safety_margin_tokens: int = DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS


def _read_bool(name: str, default: bool) -> bool:
    """Parse a permissive boolean environment variable."""

    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    raise ValueError(f"Invalid boolean value for {name}: {raw_value!r}")


def load_runtime_config() -> RuntimeConfig:
    """Load runtime configuration from environment variables."""

    return RuntimeConfig(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        ollama_model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        request_timeout_s=int(
            os.getenv("OLLAMA_REQUEST_TIMEOUT_S", str(DEFAULT_REQUEST_TIMEOUT_S))
        ),
        temperature=float(os.getenv("OLLAMA_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", str(DEFAULT_NUM_PREDICT))),
        disable_thinking=_read_bool(
            "OLLAMA_DISABLE_THINKING", DEFAULT_DISABLE_THINKING
        ),
        moderate_noise_target_tokens=int(
            os.getenv(
                "OLLAMA_MODERATE_NOISE_TARGET_TOKENS",
                str(DEFAULT_MODERATE_NOISE_TARGET_TOKENS),
            )
        ),
        full_noise_target_tokens=int(
            os.getenv(
                "OLLAMA_FULL_NOISE_TARGET_TOKENS",
                str(DEFAULT_FULL_NOISE_TARGET_TOKENS),
            )
        ),
        model_context_window=int(
            os.getenv(
                "OLLAMA_MODEL_CONTEXT_WINDOW",
                str(DEFAULT_MODEL_CONTEXT_WINDOW),
            )
        ),
        prompt_safety_margin_tokens=int(
            os.getenv(
                "OLLAMA_PROMPT_SAFETY_MARGIN_TOKENS",
                str(DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS),
            )
        ),
    )
