"""Shared runtime utilities for local semantic models."""

from __future__ import annotations

import contextlib
import io
import logging
import os
from functools import lru_cache


def select_torch_device() -> str:
    requested_device = os.getenv("SEMANTIC_RUNTIME_DEVICE", "cuda").strip().lower()
    if requested_device in {"cpu", "cuda", "mps"}:
        return _resolve_requested_device(requested_device)
    if requested_device != "auto":
        return "cpu"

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


def _resolve_requested_device(requested_device: str) -> str:
    try:
        import torch
    except ImportError:
        return "cpu"

    if requested_device == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        return "mps" if mps_backend is not None and mps_backend.is_available() else "cpu"
    return "cpu"


def get_runtime_snapshot() -> dict[str, object]:
    snapshot: dict[str, object] = {
        "torch_available": False,
        "requested_device": os.getenv("SEMANTIC_RUNTIME_DEVICE", "cuda").strip().lower(),
        "preferred_device": "cpu",
    }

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
    try:
        from gliner2 import GLiNER2
    except ImportError as exc:
        raise RuntimeError(
            "GLiNER2 is required for structured-context variants. Install the project with the context extra."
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
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Sentence Transformers is required for retrieval and structured-context variants. Install the project with the context extra."
        ) from exc

    buffer = io.StringIO()
    _silence_transformers_loading_report()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        return SentenceTransformer(model_name, device=select_torch_device())


@lru_cache(maxsize=4)
def load_cross_encoder(model_name: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Sentence Transformers is required for structured-context relation inference. Install the project with the context extra."
        ) from exc

    buffer = io.StringIO()
    _silence_transformers_loading_report()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        return CrossEncoder(model_name, device=select_torch_device())


def resolve_entailment_index(model) -> int:
    id2label = getattr(model.model.config, "id2label", {})
    normalized = {int(key): str(value).lower() for key, value in id2label.items()}
    for index, label in normalized.items():
        if "entail" in label:
            return index
    raise RuntimeError("The configured relation model does not expose an entailment label.")


def resolve_model_device(model) -> str:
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
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "FAISS is required for retrieval and structured-context neighbors. Install the project with the context extra."
        ) from exc

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def normalize_matrix(matrix):
    import numpy as np

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _silence_transformers_loading_report() -> None:
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
    logging.getLogger("transformers.utils.loading_report").setLevel(logging.ERROR)
