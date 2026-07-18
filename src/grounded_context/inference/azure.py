"""Azure Foundry chat-completions inference client."""

from __future__ import annotations

import json
import os
import socket
from threading import local
from time import perf_counter, sleep
from typing import Any
from urllib import error, request

from grounded_context.context.shared.text_blocks import approximate_token_count
from grounded_context.inference.azure_rate_limit import AzureLocalRateLimiter
from grounded_context.inference.shared import (
    ChatResult,
    InferenceError,
    ModelInfo,
)

_AZURE_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_AZURE_DEFAULT_MAX_RETRIES = 8
_AZURE_DEFAULT_INITIAL_BACKOFF_S = 2.0
_AZURE_DEFAULT_MAX_BACKOFF_S = 60.0
_AZURE_COMPLETION_TOKEN_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")
_AZURE_REASONING_EFFORT_MODEL_PREFIXES = _AZURE_COMPLETION_TOKEN_MODEL_PREFIXES
_AZURE_NO_REASONING_MODEL_PREFIXES = ("gpt-5.1",)
_AZURE_MINIMAL_REASONING_MODEL_PREFIXES = ("gpt-5",)
_AZURE_DEFAULT_REASONING_EFFORT_NONE = "none"
_AZURE_DEFAULT_REASONING_EFFORT_MINIMAL = "minimal"
_AZURE_THREAD_CONTEXT = local()


class AzureOpenAIClient:
    """Small client for Azure Foundry chat completions over a compatible API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_s: int = 120,
        tokens_per_minute_limit: int | None = None,
        requests_per_minute_limit: int | None = None,
        rate_limit_scope: str | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        configured_tokens_per_minute_limit = _read_optional_positive_int_env(
            "AZURE_OPENAI_TPM_LIMIT"
        )
        self._tokens_per_minute_limit = (
            tokens_per_minute_limit
            if tokens_per_minute_limit is not None
            else configured_tokens_per_minute_limit
        )
        configured_requests_per_minute_limit = _read_optional_positive_int_env(
            "AZURE_OPENAI_RPM_LIMIT"
        )
        rpm_safety_ratio = _read_ratio_env("AZURE_OPENAI_RPM_SAFETY_RATIO", 0.95)
        self._requests_per_minute_limit = (
            requests_per_minute_limit
            if requests_per_minute_limit is not None
            else (
                max(1, int(configured_requests_per_minute_limit * rpm_safety_ratio))
                if configured_requests_per_minute_limit is not None
                else None
            )
        )
        self._rate_limit_scope = (
            rate_limit_scope.strip()
            if rate_limit_scope is not None and rate_limit_scope.strip()
            else None
        )
        self._rate_limit_verbose = os.getenv(
            "AZURE_OPENAI_RATE_LIMIT_VERBOSE",
            "",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._rate_limiter = AzureLocalRateLimiter(
            base_url=self._base_url,
            tokens_per_minute_limit=self._tokens_per_minute_limit,
            requests_per_minute_limit=self._requests_per_minute_limit,
            verbose=self._rate_limit_verbose,
        )

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, object] | None = None,
        format: str | dict[str, object] | None = None,
        keep_alive: str | None = None,
    ) -> ChatResult:
        """Run one Azure chat-completions request and normalize the response."""

        del keep_alive
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
        }
        if options:
            if (
                "temperature" in options
                and options["temperature"] is not None
                and _supports_temperature_parameter(model)
            ):
                payload["temperature"] = options["temperature"]
            if "num_predict" in options and options["num_predict"] is not None:
                _set_output_token_limit(
                    payload,
                    model=model,
                    num_predict=options["num_predict"],
                )
            if "reasoning_effort" in options and options["reasoning_effort"] is not None:
                _set_reasoning_effort(
                    payload,
                    model=model,
                    reasoning_effort=options["reasoning_effort"],
                )
        if "reasoning_effort" not in payload:
            default_reasoning_effort = _default_reasoning_effort_for_model(model)
            if default_reasoning_effort is not None:
                _set_reasoning_effort(
                    payload,
                    model=model,
                    reasoning_effort=default_reasoning_effort,
                )
        used_response_format = False
        if format is not None:
            if isinstance(format, dict):
                payload["response_format"] = {"type": "json_object"}
                used_response_format = True
            elif isinstance(format, str):
                payload["response_format"] = {"type": format}
                used_response_format = True

        started_at = perf_counter()
        try:
            raw_response = self._post_json("/chat/completions", payload)
        except InferenceError as exc:
            if (
                not used_response_format
                or _is_retryable_capacity_error(exc)
            ):
                raise
            retry_payload = dict(payload)
            retry_payload.pop("response_format", None)
            raw_response = self._post_json("/chat/completions", retry_payload)
        latency_s = perf_counter() - started_at
        return ChatResult(
            model=str(raw_response.get("model") or model),
            content=_extract_content(raw_response),
            latency_s=latency_s,
            prompt_eval_count=_extract_usage_count(raw_response, "prompt_tokens"),
            eval_count=_extract_usage_count(raw_response, "completion_tokens"),
            done_reason=_extract_finish_reason(raw_response),
            raw=raw_response,
        )

    def warm_model(self, *, model: str, keep_alive: str | None = None) -> None:
        """No-op warmup hook for API-backed providers."""

        del model, keep_alive
        return None

    def show_model(self, model: str) -> ModelInfo:
        """Return lightweight metadata about the configured Azure endpoint."""

        return ModelInfo(
            model=model,
            context_window=None,
            raw={
                "provider": "azure",
                "base_url": self._base_url,
            },
        )

    def _post_json(self, endpoint: str, payload: dict[str, object]) -> dict[str, object]:
        """POST one JSON payload with retry/backoff for transient failures."""

        model_name = str(payload.get("model") or "")
        rate_limit_model_name = _build_rate_limit_model_name(
            model_name=model_name,
            rate_limit_scope=self._rate_limit_scope,
        )
        body = json.dumps(payload).encode("utf-8")
        api_request = request.Request(
            f"{self._base_url}{endpoint}",
            data=body,
            headers={
                "Content-Type": "application/json",
                "api-key": self._api_key,
            },
            method="POST",
        )
        max_retries = int(
            os.getenv("AZURE_OPENAI_MAX_RETRIES", str(_AZURE_DEFAULT_MAX_RETRIES))
        )
        initial_backoff_s = float(
            os.getenv(
                "AZURE_OPENAI_INITIAL_BACKOFF_S",
                str(_AZURE_DEFAULT_INITIAL_BACKOFF_S),
            )
        )
        max_backoff_s = float(
            os.getenv("AZURE_OPENAI_MAX_BACKOFF_S", str(_AZURE_DEFAULT_MAX_BACKOFF_S))
        )

        attempt = 0
        backoff_s = max(0.1, initial_backoff_s)
        estimated_tokens = _estimate_request_tokens(payload)
        while True:
            attempt += 1
            target, token_reservation, request_timestamp = self._rate_limiter.reserve(
                model=rate_limit_model_name,
                estimated_tokens=estimated_tokens,
            )
            try:
                with request.urlopen(api_request, timeout=self._timeout_s) as response:
                    raw_response = json.load(response)
                    actual_tokens = _extract_total_usage_count(raw_response)
                    if actual_tokens is not None:
                        self._rate_limiter.reconcile(
                            target=target,
                            original_reservation=token_reservation,
                            actual_tokens=actual_tokens,
                        )
                    return raw_response
            except error.HTTPError as exc:
                self._rate_limiter.release(
                    target=target,
                    token_reservation=token_reservation,
                    request_timestamp=request_timestamp,
                )
                details = exc.read().decode("utf-8", errors="replace")
                if (
                    exc.code in _AZURE_RETRYABLE_STATUS_CODES
                    and attempt <= max_retries
                ):
                    retry_after_s = _parse_retry_after_seconds(exc)
                    sleep_s = min(
                        retry_after_s if retry_after_s is not None else backoff_s,
                        max_backoff_s,
                    )
                    print(
                        f"{_azure_retry_log_prefix(model_name)} "
                        f"retryable HTTP {exc.code} on attempt {attempt}/{max_retries + 1}; "
                        f"sleeping {sleep_s:.1f}s",
                        flush=True,
                    )
                    sleep(sleep_s)
                    backoff_s = min(backoff_s * 2.0, max_backoff_s)
                    continue
                raise InferenceError(f"Azure returned HTTP {exc.code}: {details}") from exc
            except (TimeoutError, socket.timeout) as exc:
                self._rate_limiter.release(
                    target=target,
                    token_reservation=token_reservation,
                    request_timestamp=request_timestamp,
                )
                if attempt <= max_retries:
                    sleep_s = min(backoff_s, max_backoff_s)
                    print(
                        f"{_azure_retry_log_prefix(model_name)} "
                        f"read timeout on attempt {attempt}/{max_retries + 1}; "
                        f"sleeping {sleep_s:.1f}s",
                        flush=True,
                    )
                    sleep(sleep_s)
                    backoff_s = min(backoff_s * 2.0, max_backoff_s)
                    continue
                raise InferenceError(
                    f"Azure request to {self._base_url}{endpoint} timed out."
                ) from exc
            except error.URLError as exc:
                self._rate_limiter.release(
                    target=target,
                    token_reservation=token_reservation,
                    request_timestamp=request_timestamp,
                )
                if attempt <= max_retries:
                    sleep_s = min(backoff_s, max_backoff_s)
                    print(
                        f"{_azure_retry_log_prefix(model_name)} "
                        f"transient connection error on attempt {attempt}/{max_retries + 1}: "
                        f"{exc.reason}; sleeping {sleep_s:.1f}s",
                        flush=True,
                    )
                    sleep(sleep_s)
                    backoff_s = min(backoff_s * 2.0, max_backoff_s)
                    continue
                raise InferenceError(
                    f"Could not reach Azure endpoint at {self._base_url}: {exc.reason}"
                ) from exc


def _read_optional_positive_int_env(name: str) -> int | None:
    """Read one optional positive integer environment variable."""

    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return None
    parsed = int(raw_value)
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer when set.")
    return parsed


def set_azure_request_label(label: str | None) -> None:
    """Attach one optional logical caller label to the current thread."""

    if label is None or not label.strip():
        clear_azure_request_label()
        return
    _AZURE_THREAD_CONTEXT.judge_name = label.strip()


def clear_azure_request_label() -> None:
    """Remove any previously attached logical caller label from the current thread."""

    if hasattr(_AZURE_THREAD_CONTEXT, "judge_name"):
        delattr(_AZURE_THREAD_CONTEXT, "judge_name")


def _azure_retry_log_prefix(model_name: str) -> str:
    """Build the retry-log prefix including any thread-local judge label."""

    judge_name = getattr(_AZURE_THREAD_CONTEXT, "judge_name", None)
    if judge_name:
        return f"[azure][judge={judge_name}][model={model_name or '<unknown>'}]"
    return f"[azure][model={model_name or '<unknown>'}]"


def _read_ratio_env(name: str, default: float) -> float:
    """Read one optional ratio environment variable constrained to (0, 1]."""

    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    parsed = float(raw_value)
    if not 0.0 < parsed <= 1.0:
        raise ValueError(f"{name} must be within (0, 1].")
    return parsed


def _estimate_request_tokens(payload: dict[str, object]) -> int:
    """Approximate the token footprint used for local Azure rate limiting."""

    prompt_parts: list[str] = []
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if isinstance(role, str) and role.strip():
                prompt_parts.append(role.strip())
            if isinstance(content, str) and content.strip():
                prompt_parts.append(content.strip())
    estimated_prompt_tokens = approximate_token_count("\n".join(prompt_parts))
    max_tokens = payload.get("max_completion_tokens", payload.get("max_tokens"))
    try:
        estimated_output_tokens = max(0, int(max_tokens))
    except (TypeError, ValueError):
        estimated_output_tokens = 0
    return max(1, estimated_prompt_tokens + estimated_output_tokens)


def _build_rate_limit_model_name(
    *,
    model_name: str,
    rate_limit_scope: str | None,
) -> str:
    """Build the local rate-limit partition key suffix for one logical caller."""

    if rate_limit_scope is None:
        return model_name
    return f"{model_name}#scope={rate_limit_scope}"


def _requires_max_completion_tokens(model: str) -> bool:
    """Return whether this deployment expects max_completion_tokens on chat calls."""

    normalized_model = model.strip().lower()
    return normalized_model.startswith(_AZURE_COMPLETION_TOKEN_MODEL_PREFIXES)


def _supports_temperature_parameter(model: str) -> bool:
    """Return whether this deployment accepts the temperature parameter."""

    return not _requires_max_completion_tokens(model)


def _set_output_token_limit(
    payload: dict[str, object],
    *,
    model: str,
    num_predict: object,
) -> None:
    """Write the model-compatible output token limit field into one payload."""

    field_name = (
        "max_completion_tokens"
        if _requires_max_completion_tokens(model)
        else "max_tokens"
    )
    payload[field_name] = num_predict


def _supports_reasoning_effort_parameter(model: str) -> bool:
    """Return whether this deployment accepts the reasoning_effort parameter."""

    normalized_model = model.strip().lower()
    return normalized_model.startswith(_AZURE_REASONING_EFFORT_MODEL_PREFIXES)


def _default_reasoning_effort_for_model(model: str) -> str | None:
    """Resolve the default reasoning effort for one Azure deployment."""

    if not _supports_reasoning_effort_parameter(model):
        return None
    raw_value = os.getenv("AZURE_OPENAI_REASONING_EFFORT")
    if raw_value is None or not raw_value.strip():
        normalized_model = model.strip().lower()
        if normalized_model.startswith(_AZURE_NO_REASONING_MODEL_PREFIXES):
            return _AZURE_DEFAULT_REASONING_EFFORT_NONE
        if normalized_model.startswith(_AZURE_MINIMAL_REASONING_MODEL_PREFIXES):
            return _AZURE_DEFAULT_REASONING_EFFORT_MINIMAL
        return None
    return raw_value.strip()


def _set_reasoning_effort(
    payload: dict[str, object],
    *,
    model: str,
    reasoning_effort: object,
) -> None:
    """Write the model-compatible reasoning-effort field into one payload."""

    if not _supports_reasoning_effort_parameter(model):
        return
    payload["reasoning_effort"] = reasoning_effort


def _parse_retry_after_seconds(exc: error.HTTPError) -> float | None:
    """Extract provider retry hints from standard or Azure-specific headers."""

    headers = getattr(exc, "headers", None)
    if headers is None:
        return None

    retry_after = headers.get("Retry-After")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            return None

    for header_name in ("x-ratelimit-reset-ms", "retry-after-ms"):
        value = headers.get(header_name)
        if not value:
            continue
        try:
            return max(0.0, float(value) / 1000.0)
        except ValueError:
            continue

    return None


def _is_retryable_capacity_error(exc: InferenceError) -> bool:
    """Return whether one inference error reflects retryable provider capacity pressure."""

    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "http 408",
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "ratelimitreached",
            "too many requests",
            "high demand",
        )
    )


def _extract_usage_count(payload: dict[str, Any], field_name: str) -> int | None:
    """Extract one token-usage counter from a chat-completions payload."""

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    value = usage.get(field_name)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_total_usage_count(payload: dict[str, Any]) -> int | None:
    """Extract total token usage when the provider returns both prompt and completion."""

    prompt_tokens = _extract_usage_count(payload, "prompt_tokens")
    completion_tokens = _extract_usage_count(payload, "completion_tokens")
    if prompt_tokens is None and completion_tokens is None:
        return None
    return int(prompt_tokens or 0) + int(completion_tokens or 0)


def _extract_finish_reason(payload: dict[str, Any]) -> str | None:
    """Extract the first finish reason from a chat-completions payload."""

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    finish_reason = choice.get("finish_reason")
    return str(finish_reason) if finish_reason is not None else None


def _extract_content(payload: dict[str, Any]) -> str:
    """Extract text content from a chat-completions response payload."""

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    message = choice.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                text_value = item.get("text")
                if isinstance(text_value, str):
                    text_parts.append(text_value)
        return "\n".join(part.strip() for part in text_parts if part.strip()).strip()
    return str(content).strip()
