"""Runtime configuration for local and Azure-backed model execution."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M"
DEFAULT_REQUEST_TIMEOUT_S = 600
DEFAULT_TEMPERATURE = 0.0
DEFAULT_NUM_PREDICT = 192
DEFAULT_DISABLE_THINKING = True
DEFAULT_OLLAMA_KEEP_ALIVE = "15m"
DEFAULT_OLLAMA_PREWARM = True
DEFAULT_MODERATE_NOISE_TARGET_TOKENS = 1200
DEFAULT_FULL_NOISE_TARGET_TOKENS = 2400
DEFAULT_MODEL_CONTEXT_WINDOW = 4096
DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS = 512
DEFAULT_WINDOW_SUMMARY_TARGET_RATIO = 0.35
DEFAULT_WINDOW_SUMMARY_MIN_TARGET_TOKENS = 900
DEFAULT_WINDOW_SUMMARY_MAX_TARGET_TOKENS = 1400
DEFAULT_WINDOW_SUMMARY_MARGIN_RATIO = 0.05
DEFAULT_SEMANTIC_RUNTIME_DEVICE = "cuda"
DEFAULT_AZURE_OPENAI_API_VERSION = "v1"
DEFAULT_AZURE_OPENAI_PROJECT_ENDPOINT = None
DEFAULT_AZURE_GENERATOR_MODEL = "gpt-4.1-mini"


@dataclass(frozen=True)
class RuntimeConfig:
    """Simple configuration container for local and Azure inference."""

    llm_provider: str = DEFAULT_LLM_PROVIDER
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    request_timeout_s: int = DEFAULT_REQUEST_TIMEOUT_S
    temperature: float = DEFAULT_TEMPERATURE
    num_predict: int = DEFAULT_NUM_PREDICT
    disable_thinking: bool = DEFAULT_DISABLE_THINKING
    ollama_keep_alive: str | None = DEFAULT_OLLAMA_KEEP_ALIVE
    ollama_prewarm: bool = DEFAULT_OLLAMA_PREWARM
    moderate_noise_target_tokens: int = DEFAULT_MODERATE_NOISE_TARGET_TOKENS
    full_noise_target_tokens: int = DEFAULT_FULL_NOISE_TARGET_TOKENS
    model_context_window: int = DEFAULT_MODEL_CONTEXT_WINDOW
    prompt_safety_margin_tokens: int = DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS
    window_summary_target_ratio: float = DEFAULT_WINDOW_SUMMARY_TARGET_RATIO
    window_summary_min_target_tokens: int = DEFAULT_WINDOW_SUMMARY_MIN_TARGET_TOKENS
    window_summary_max_target_tokens: int = DEFAULT_WINDOW_SUMMARY_MAX_TARGET_TOKENS
    window_summary_margin_ratio: float = DEFAULT_WINDOW_SUMMARY_MARGIN_RATIO
    semantic_runtime_device: str = DEFAULT_SEMANTIC_RUNTIME_DEVICE
    azure_openai_base_url: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str = DEFAULT_AZURE_OPENAI_API_VERSION
    azure_generator_model: str | None = DEFAULT_AZURE_GENERATOR_MODEL

    @property
    def generator_model(self) -> str:
        if self.llm_provider == "azure":
            return (self.azure_generator_model or self.ollama_model).strip()
        return self.ollama_model

    @property
    def llm_base_url(self) -> str:
        if self.llm_provider == "azure":
            if not self.azure_openai_base_url:
                raise ValueError(
                    "AZURE_OPENAI_BASE_URL or AZURE_OPENAI_PROJECT_ENDPOINT must be set when LLM_PROVIDER=azure."
                )
            return self.azure_openai_base_url
        return self.ollama_base_url

    @property
    def llm_keep_alive(self) -> str | None:
        return self.ollama_keep_alive if self.llm_provider == "ollama" else None

    @property
    def llm_prewarm(self) -> bool:
        return self.ollama_prewarm if self.llm_provider == "ollama" else False

    @property
    def execution_framework(self) -> str:
        return self.llm_provider


def _read_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw_value!r}")


def _read_optional_string(name: str, default: str | None) -> str | None:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    stripped = raw_value.strip()
    return stripped or None


def _normalize_azure_openai_base_url(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().rstrip("/")
    if not normalized:
        return None

    for suffix in ("/responses", "/chat/completions", "/completions"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break

    if normalized.endswith("/openai/v1"):
        return normalized

    if "/api/projects/" in normalized:
        return f"{normalized}/openai/v1"

    if normalized.endswith(".openai.azure.com") or normalized.endswith(".services.ai.azure.com"):
        return f"{normalized}/openai/v1"

    return normalized


def load_runtime_config() -> RuntimeConfig:
    llm_provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    if llm_provider not in {"ollama", "azure"}:
        llm_provider = DEFAULT_LLM_PROVIDER

    return RuntimeConfig(
        llm_provider=llm_provider,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        ollama_model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        request_timeout_s=int(os.getenv("OLLAMA_REQUEST_TIMEOUT_S", str(DEFAULT_REQUEST_TIMEOUT_S))),
        temperature=float(os.getenv("OLLAMA_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", str(DEFAULT_NUM_PREDICT))),
        disable_thinking=_read_bool("OLLAMA_DISABLE_THINKING", DEFAULT_DISABLE_THINKING),
        ollama_keep_alive=_read_optional_string("OLLAMA_KEEP_ALIVE", DEFAULT_OLLAMA_KEEP_ALIVE),
        ollama_prewarm=_read_bool("OLLAMA_PREWARM", DEFAULT_OLLAMA_PREWARM),
        moderate_noise_target_tokens=int(
            os.getenv("OLLAMA_MODERATE_NOISE_TARGET_TOKENS", str(DEFAULT_MODERATE_NOISE_TARGET_TOKENS))
        ),
        full_noise_target_tokens=int(
            os.getenv("OLLAMA_FULL_NOISE_TARGET_TOKENS", str(DEFAULT_FULL_NOISE_TARGET_TOKENS))
        ),
        model_context_window=int(os.getenv("OLLAMA_MODEL_CONTEXT_WINDOW", str(DEFAULT_MODEL_CONTEXT_WINDOW))),
        prompt_safety_margin_tokens=int(
            os.getenv("OLLAMA_PROMPT_SAFETY_MARGIN_TOKENS", str(DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS))
        ),
        window_summary_target_ratio=float(
            os.getenv("OLLAMA_WINDOW_SUMMARY_TARGET_RATIO", str(DEFAULT_WINDOW_SUMMARY_TARGET_RATIO))
        ),
        window_summary_min_target_tokens=int(
            os.getenv("OLLAMA_WINDOW_SUMMARY_MIN_TARGET_TOKENS", str(DEFAULT_WINDOW_SUMMARY_MIN_TARGET_TOKENS))
        ),
        window_summary_max_target_tokens=int(
            os.getenv("OLLAMA_WINDOW_SUMMARY_MAX_TARGET_TOKENS", str(DEFAULT_WINDOW_SUMMARY_MAX_TARGET_TOKENS))
        ),
        window_summary_margin_ratio=float(
            os.getenv("OLLAMA_WINDOW_SUMMARY_MARGIN_RATIO", str(DEFAULT_WINDOW_SUMMARY_MARGIN_RATIO))
        ),
        semantic_runtime_device=os.getenv("SEMANTIC_RUNTIME_DEVICE", DEFAULT_SEMANTIC_RUNTIME_DEVICE).strip().lower(),
        azure_openai_base_url=_normalize_azure_openai_base_url(
            os.getenv("AZURE_OPENAI_BASE_URL")
            or os.getenv("AZURE_OPENAI_PROJECT_ENDPOINT")
            or DEFAULT_AZURE_OPENAI_PROJECT_ENDPOINT
        ),
        azure_openai_api_key=_read_optional_string("AZURE_OPENAI_API_KEY", None),
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", DEFAULT_AZURE_OPENAI_API_VERSION).strip(),
        azure_generator_model=_read_optional_string("AZURE_GENERATOR_MODEL", DEFAULT_AZURE_GENERATOR_MODEL),
    )
