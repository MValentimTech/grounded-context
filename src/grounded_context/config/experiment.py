"""Experiment-scoped configuration for corpus preparation and reproducibility.

This module is the main governance point for experiment-level seeds and
other reproducibility controls shared across dataset preparation and execution.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass


DEFAULT_MODERATE_NOISE_RATIO = 0.5
DEFAULT_EXPERIMENT_CONTEXT_WINDOW_LIMIT = 300000
DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS = 512
DEFAULT_EXPERIMENT_RANDOM_SEED = 20260630
DEFAULT_AUDIT_SAMPLE_RATE = 0.10


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration that governs reproducibility, prompt safety, and audit sampling."""

    moderate_noise_ratio: float = DEFAULT_MODERATE_NOISE_RATIO
    experiment_context_window_limit: int = DEFAULT_EXPERIMENT_CONTEXT_WINDOW_LIMIT
    prompt_safety_margin_tokens: int = DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS
    experiment_random_seed: int = DEFAULT_EXPERIMENT_RANDOM_SEED
    experiment_case_selection_seed: int | None = None
    audit_sample_rate: float = DEFAULT_AUDIT_SAMPLE_RATE
    audit_sample_seed: int | None = None
    analysis_bootstrap_seed: int | None = None


def _resolve_component_seed(
    *,
    master_seed: int,
    configured_seed: int | None,
    override_seed: int | None,
    namespace: str,
) -> int:
    if override_seed is not None:
        return int(override_seed)
    if configured_seed is not None:
        return int(configured_seed)
    return derive_experiment_seed(master_seed, namespace)


def _load_optional_int_env(name: str) -> int | None:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return None
    return int(raw_value)


def derive_experiment_seed(master_seed: int, *parts: object) -> int:
    """Derive one stable 32-bit seed from the experiment master seed."""

    seed_material = "|".join(str(part) for part in (master_seed, *parts))
    digest = hashlib.sha256(seed_material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % (2**32)


def resolve_experiment_case_selection_seed(
    experiment_config: ExperimentConfig,
    *,
    master_seed: int | None = None,
    override_seed: int | None = None,
) -> int:
    """Resolve the effective experiment-case selection seed."""

    resolved_master_seed = (
        experiment_config.experiment_random_seed
        if master_seed is None
        else int(master_seed)
    )
    return _resolve_component_seed(
        master_seed=resolved_master_seed,
        configured_seed=experiment_config.experiment_case_selection_seed,
        override_seed=override_seed,
        namespace="experiment_cases",
    )


def resolve_audit_sample_seed(
    experiment_config: ExperimentConfig,
    *,
    master_seed: int | None = None,
    override_seed: int | None = None,
) -> int:
    """Resolve the effective human-audit sampling seed."""

    resolved_master_seed = (
        experiment_config.experiment_random_seed
        if master_seed is None
        else int(master_seed)
    )
    return _resolve_component_seed(
        master_seed=resolved_master_seed,
        configured_seed=experiment_config.audit_sample_seed,
        override_seed=override_seed,
        namespace="human_audit",
    )


def resolve_analysis_bootstrap_seed(
    experiment_config: ExperimentConfig,
    *,
    master_seed: int | None = None,
    override_seed: int | None = None,
) -> int:
    """Resolve the effective bootstrap seed used by post-audit analysis."""

    resolved_master_seed = (
        experiment_config.experiment_random_seed
        if master_seed is None
        else int(master_seed)
    )
    return _resolve_component_seed(
        master_seed=resolved_master_seed,
        configured_seed=experiment_config.analysis_bootstrap_seed,
        override_seed=override_seed,
        namespace="analysis_bootstrap",
    )



def load_experiment_config() -> ExperimentConfig:
    """Load experiment-governed defaults and environment overrides."""

    return ExperimentConfig(
        moderate_noise_ratio=float(
            os.getenv(
                "EXPERIMENT_MODERATE_NOISE_RATIO",
                str(DEFAULT_MODERATE_NOISE_RATIO),
            )
        ),
        experiment_context_window_limit=int(
            os.getenv(
                "EXPERIMENT_CONTEXT_WINDOW_LIMIT",
                str(DEFAULT_EXPERIMENT_CONTEXT_WINDOW_LIMIT),
            )
        ),
        prompt_safety_margin_tokens=int(
            os.getenv(
                "EXPERIMENT_PROMPT_SAFETY_MARGIN_TOKENS",
                str(DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS),
            )
        ),
        experiment_random_seed=int(
            os.getenv(
                "EXPERIMENT_RANDOM_SEED",
                str(DEFAULT_EXPERIMENT_RANDOM_SEED),
            )
        ),
        experiment_case_selection_seed=_load_optional_int_env(
            "EXPERIMENT_CASE_SELECTION_SEED"
        ),
        audit_sample_rate=float(
            os.getenv(
                "EXPERIMENT_AUDIT_SAMPLE_RATE",
                str(DEFAULT_AUDIT_SAMPLE_RATE),
            )
        ),
        audit_sample_seed=_load_optional_int_env(
            "EXPERIMENT_AUDIT_SAMPLE_SEED"
        ),
        analysis_bootstrap_seed=_load_optional_int_env(
            "EXPERIMENT_ANALYSIS_BOOTSTRAP_SEED"
        ),
    )
