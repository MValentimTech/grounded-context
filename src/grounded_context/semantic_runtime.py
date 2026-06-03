"""Shared runtime utilities for local semantic models."""

from __future__ import annotations

import contextlib
import io
import logging
from functools import lru_cache


def select_torch_device() -> str:
    """Pick the strongest local torch device that is available."""

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"

    return "cpu"


def get_runtime_snapshot() -> dict[str, object]:
    """Expose the local accelerator state for run logs."""

    snapshot: dict[str, object] = {"torch_available": False, "preferred_device": "cpu"}

    try:
        import torch
    except ImportError:
        return snapshot

    snapshot["torch_available"] = True
    snapshot["preferred_device"] = select_torch_device()
    snapshot["cuda_available"] = torch.cuda.is_available()
    snapshot["cuda_device_count"] = torch.cuda.device_count()

    if torch.cuda.is_available():
        snapshot["cuda_devices"] = [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ]

    return snapshot


@lru_cache(maxsize=4)
def load_gliner_model(model_name: str):
    """Load and cache the configured GLiNER2 model."""

    try:
        from gliner2 import GLiNER2
    except ImportError as exc:
        raise RuntimeError(
            "GLiNER2 is required for structured-context variants. "
            "Install the project with the context extra."
        ) from exc

    buffer = io.StringIO()
    _silence_transformers_loading_report()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        model = GLiNER2.from_pretrained(model_name)

    if hasattr(model, "to"):
        model.to(select_torch_device())

    return model


@lru_cache(maxsize=4)
def load_sentence_transformer(model_name: str):
    """Load and cache the configured embedding model."""

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Sentence Transformers is required for retrieval and structured-context variants. "
            "Install the project with the context extra."
        ) from exc

    buffer = io.StringIO()
    _silence_transformers_loading_report()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        return SentenceTransformer(model_name, device=select_torch_device())


@lru_cache(maxsize=4)
def load_cross_encoder(model_name: str):
    """Load and cache the configured pairwise relation model."""

    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Sentence Transformers is required for structured-context relation inference. "
            "Install the project with the context extra."
        ) from exc

    buffer = io.StringIO()
    _silence_transformers_loading_report()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        return CrossEncoder(model_name, device=select_torch_device())


def resolve_entailment_index(model) -> int:
    """Resolve which output index represents entailment for the current model."""

    id2label = getattr(model.model.config, "id2label", {})
    normalized = {int(key): str(value).lower() for key, value in id2label.items()}
    for index, label in normalized.items():
        if "entail" in label:
            return index
    raise RuntimeError("The configured relation model does not expose an entailment label.")


def resolve_model_device(model) -> str:
    """Best-effort extraction of the active device from a loaded model."""

    if hasattr(model, "device"):
        return str(model.device)

    nested_model = getattr(model, "model", None)
    if nested_model is not None and hasattr(nested_model, "device"):
        return str(nested_model.device)

    try:
        parameter = next(model.parameters())
    except Exception:
        return "unknown"

    return str(parameter.device)


def build_faiss_index(embeddings):
    """Build a cosine-similarity FAISS index over normalized embeddings."""

    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "FAISS is required for retrieval and structured-context neighbors. "
            "Install the project with the context extra."
        ) from exc

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def normalize_matrix(matrix):
    """L2-normalize a dense numpy matrix row-wise."""

    import numpy as np

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _silence_transformers_loading_report() -> None:
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
    logging.getLogger("transformers.utils.loading_report").setLevel(logging.ERROR)
