"""Runtime configuration for local and Azure-backed model execution."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_LOCAL_GENERATOR_MODEL = "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M"
DEFAULT_LOCAL_SUMMARY_MODEL = None
DEFAULT_LLM_REQUEST_TIMEOUT_S = 600
DEFAULT_GENERATION_TEMPERATURE = 0.0
DEFAULT_GENERATION_MAX_TOKENS = 256
DEFAULT_DISABLE_THINKING = True
DEFAULT_LOCAL_MODEL_KEEP_ALIVE = "15m"
DEFAULT_LOCAL_MODEL_PREWARM = True
DEFAULT_SEMANTIC_MODELS_DEVICE = "cuda"
DEFAULT_AZURE_OPENAI_BASE_URL = None
DEFAULT_AZURE_GENERATOR_MODEL = "gpt-5-mini"
DEFAULT_AZURE_SUMMARY_MODEL = "gpt-5-mini"


@dataclass(frozen=True)
class RuntimeConfig:
    """Simple configuration container for local and Azure inference."""

    llm_provider: str = DEFAULT_LLM_PROVIDER
    summary_provider: str | None = None
    local_llm_base_url: str = DEFAULT_LOCAL_LLM_BASE_URL
    local_generator_model: str = DEFAULT_LOCAL_GENERATOR_MODEL
    local_summary_model: str | None = DEFAULT_LOCAL_SUMMARY_MODEL
    request_timeout_s: int = DEFAULT_LLM_REQUEST_TIMEOUT_S
    temperature: float = DEFAULT_GENERATION_TEMPERATURE
    num_predict: int = DEFAULT_GENERATION_MAX_TOKENS
    disable_thinking: bool = DEFAULT_DISABLE_THINKING
    local_llm_keep_alive: str | None = DEFAULT_LOCAL_MODEL_KEEP_ALIVE
    local_llm_prewarm: bool = DEFAULT_LOCAL_MODEL_PREWARM
    semantic_models_device: str = DEFAULT_SEMANTIC_MODELS_DEVICE
    azure_openai_base_url: str | None = None
    azure_openai_api_key: str | None = None
    azure_generator_model: str | None = DEFAULT_AZURE_GENERATOR_MODEL
    azure_summary_model: str | None = DEFAULT_AZURE_SUMMARY_MODEL

    @property
    def generator_model(self) -> str:
        if self.llm_provider == "azure":
            return (self.azure_generator_model or self.local_generator_model).strip()
        return self.local_generator_model

    @property
    def llm_base_url(self) -> str:
        return self._resolve_provider_base_url(self.llm_provider)

    @property
    def llm_keep_alive(self) -> str | None:
        return self.local_llm_keep_alive if self.llm_provider == "ollama" else None

    @property
    def llm_prewarm(self) -> bool:
        return self.local_llm_prewarm if self.llm_provider == "ollama" else False

    @property
    def execution_framework(self) -> str:
        return self.llm_provider

    @property
    def summary_execution_provider(self) -> str:
        return (self.summary_provider or self.llm_provider).strip().lower()

    @property
    def summary_model(self) -> str:
        if self.summary_execution_provider == "azure":
            return (
                self.azure_summary_model
                or self.azure_generator_model
                or self.local_generator_model
            ).strip()
        return (self.local_summary_model or self.local_generator_model).strip()

    @property
    def summary_base_url(self) -> str:
        return self._resolve_provider_base_url(self.summary_execution_provider)

    @property
    def summary_keep_alive(self) -> str | None:
        return (
            self.local_llm_keep_alive
            if self.summary_execution_provider == "ollama"
            else None
        )

    @property
    def summary_prewarm(self) -> bool:
        return (
            self.local_llm_prewarm
            if self.summary_execution_provider == "ollama"
            else False
        )

    def _resolve_provider_base_url(self, provider: str) -> str:
        if provider == "azure":
            if not self.azure_openai_base_url:
                raise ValueError(
                    "AZURE_OPENAI_BASE_URL or AZURE_OPENAI_PROJECT_ENDPOINT must be set when using Azure AI."
                )
            return self.azure_openai_base_url
        return self.local_llm_base_url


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
    summary_provider = _read_optional_string("SUMMARY_PROVIDER", None)
    if summary_provider is not None:
        summary_provider = summary_provider.strip().lower()
        if summary_provider not in {"ollama", "azure"}:
            raise ValueError(
                "SUMMARY_PROVIDER must be either 'ollama' or 'azure' when set."
            )

    return RuntimeConfig(
        llm_provider=llm_provider,
        summary_provider=summary_provider,
        local_llm_base_url=os.getenv("LOCAL_LLM_BASE_URL", DEFAULT_LOCAL_LLM_BASE_URL),
        local_generator_model=os.getenv("LOCAL_GENERATOR_MODEL", DEFAULT_LOCAL_GENERATOR_MODEL),
        local_summary_model=_read_optional_string(
            "LOCAL_SUMMARY_MODEL",
            DEFAULT_LOCAL_SUMMARY_MODEL,
        ),
        request_timeout_s=int(os.getenv("LLM_REQUEST_TIMEOUT_S", str(DEFAULT_LLM_REQUEST_TIMEOUT_S))),
        temperature=float(os.getenv("LLM_TEMPERATURE", str(DEFAULT_GENERATION_TEMPERATURE))),
        num_predict=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", str(DEFAULT_GENERATION_MAX_TOKENS))),
        disable_thinking=_read_bool("LLM_DISABLE_THINKING", DEFAULT_DISABLE_THINKING),
        local_llm_keep_alive=_read_optional_string("LOCAL_LLM_KEEP_ALIVE", DEFAULT_LOCAL_MODEL_KEEP_ALIVE),
        local_llm_prewarm=_read_bool("LOCAL_LLM_PREWARM", DEFAULT_LOCAL_MODEL_PREWARM),
        semantic_models_device=os.getenv("SEMANTIC_MODELS_DEVICE", DEFAULT_SEMANTIC_MODELS_DEVICE).strip().lower(),
        azure_openai_base_url=_normalize_azure_openai_base_url(
            os.getenv("AZURE_OPENAI_BASE_URL")
            or os.getenv("AZURE_OPENAI_PROJECT_ENDPOINT")
            or DEFAULT_AZURE_OPENAI_BASE_URL
        ),
        azure_openai_api_key=_read_optional_string("AZURE_OPENAI_API_KEY", None),
        azure_generator_model=_read_optional_string("AZURE_GENERATOR_MODEL", DEFAULT_AZURE_GENERATOR_MODEL),
        azure_summary_model=_read_optional_string(
            "AZURE_SUMMARY_MODEL",
            DEFAULT_AZURE_SUMMARY_MODEL,
        ),
    )
