"""Persistent prepared-resource storage reused across experiment runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from grounded_context.artifacts.io import load_json, write_json
from grounded_context.config.retrieval import RetrievalConfig
from grounded_context.config.structured_context import StructuringConfig
from grounded_context.context.retrieval.chunks import RetrievalChunk
from grounded_context.context.retrieval.corpus import PreparedRetrievalCorpus
from grounded_context.context.retrieval.graph_build import build_runtime_graph_artifacts
from grounded_context.context.retrieval.ranking import _BM25Scorer
from grounded_context.context.shared.semantic_models import build_faiss_index
from grounded_context.context.shared.text_blocks import (
    SourceTextBlock,
    sanitize_model_facing_context,
)
from grounded_context.context.structure import (
    StructuredContextBlock,
    structured_blocks_from_payload,
    structured_blocks_to_payload,
)
from grounded_context.execution.records import Case


_READY_RAGTRUTH_ROOT = (
    Path(__file__).resolve().parents[3] / "data" / "ready" / "ragtruth"
)
_RESOURCE_ROOT = _READY_RAGTRUTH_ROOT / "resources"
_LEGACY_RESOURCE_ROOT = (
    Path(__file__).resolve().parents[3] / "data" / "ready" / "resources"
)


def _stable_short_hash(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _build_case_collection_label(
    case_ids: tuple[str, ...],
    *,
    prefix: str,
    suffix_hash: str,
) -> str:
    if not case_ids:
        return f"{prefix}_empty__{suffix_hash}"
    first_case_id = case_ids[0]
    last_case_id = case_ids[-1]
    return (
        f"{prefix}_cases_{len(case_ids)}__"
        f"{first_case_id}_to_{last_case_id}__{suffix_hash}"
    )


def _retrieval_corpus_label(corpus_hash: str) -> str:
    return f"corpus_{corpus_hash}"


def _path_token(value: str) -> str:
    compact = "".join(
        char if char.isalnum() or char in {".", "-", "_"} else "_"
        for char in value.strip()
    )
    while "__" in compact:
        compact = compact.replace("__", "_")
    compact = compact.strip("_")
    return compact or "unknown"


def _summary_variant_from_artifact_key(artifact_key: str) -> str:
    summary_variant, separator, _ = artifact_key.rpartition("_comp_")
    if not separator or not summary_variant:
        raise ValueError(f"Invalid summary artifact key: {artifact_key}")
    return summary_variant


def _summary_compact_label(artifact_key: str) -> str:
    summary_variant = _summary_variant_from_artifact_key(artifact_key)
    return artifact_key[len(summary_variant) + 1 :]


def _summary_corpus_hash(
    ordered_case_ids: tuple[str, ...],
    source_text: str,
) -> str:
    return _stable_short_hash(
        {
            "ordered_case_ids": list(ordered_case_ids),
            "source_text_hash": _text_hash(source_text),
        }
    )


def _summary_config_hash(
    *,
    artifact_key: str,
    summary_provider: str,
    summary_model: str,
) -> str:
    return _stable_short_hash(
        {
            "artifact_key": artifact_key,
            "summary_provider": summary_provider,
            "summary_model": summary_model,
        }
    )


def _summary_corpus_dir(
    *,
    ordered_case_ids: tuple[str, ...],
    source_text: str,
    artifact_key: str,
) -> Path:
    summary_variant = _summary_variant_from_artifact_key(artifact_key)
    corpus_hash = _summary_corpus_hash(ordered_case_ids, source_text)
    return (
        _RESOURCE_ROOT
        / "corpora"
        / "summaries"
        / summary_variant
        / f"corpus_{corpus_hash}"
    )


def _summary_artifact_filename(
    *,
    artifact_key: str,
    summary_provider: str,
    summary_model: str,
) -> str:
    compact_label = _summary_compact_label(artifact_key)
    provider_label = _path_token(summary_provider)
    model_label = _path_token(summary_model)
    config_hash = _summary_config_hash(
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    return (
        f"{compact_label}__{provider_label}__{model_label}"
        f"__cfg_{config_hash}.json"
    )


def _summary_corpus_manifest_payload(
    *,
    ordered_case_ids: tuple[str, ...],
    source_text: str,
    artifact_key: str,
    artifact_files: tuple[str, ...],
) -> dict[str, object]:
    return {
        "summary_variant": _summary_variant_from_artifact_key(artifact_key),
        "case_count": len(ordered_case_ids),
        "ordered_case_ids": list(ordered_case_ids),
        "source_text_hash": _text_hash(source_text),
        "artifact_files": list(artifact_files),
    }


def _source_blocks_to_payload(
    source_blocks: tuple[SourceTextBlock, ...],
) -> list[dict[str, str]]:
    return [{"title": block.title, "text": block.text} for block in source_blocks]


def _source_blocks_from_payload(
    payload: list[dict[str, object]] | tuple[dict[str, object], ...],
) -> tuple[SourceTextBlock, ...]:
    return tuple(
        SourceTextBlock(
            title=str(item.get("title") or ""),
            text=str(item.get("text") or ""),
        )
        for item in payload
    )


def _retrieval_chunks_to_payload(
    chunks: tuple[RetrievalChunk, ...],
) -> list[dict[str, object]]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "document_index": chunk.document_index,
            "document_title": chunk.document_title,
            "text": chunk.text,
            "token_count": chunk.token_count,
            "sentence_start": chunk.sentence_start,
            "sentence_end": chunk.sentence_end,
            "lexical_tokens": list(chunk.lexical_tokens),
            "provenance_case_ids": list(chunk.provenance_case_ids),
        }
        for chunk in chunks
    ]


def _retrieval_chunks_from_payload(
    payload: list[dict[str, object]] | tuple[dict[str, object], ...],
) -> tuple[RetrievalChunk, ...]:
    return tuple(
        RetrievalChunk(
            chunk_id=str(item["chunk_id"]),
            document_index=int(item["document_index"]),
            document_title=str(item.get("document_title") or ""),
            text=str(item.get("text") or ""),
            token_count=int(item.get("token_count") or 0),
            sentence_start=int(item.get("sentence_start") or 0),
            sentence_end=int(item.get("sentence_end") or 0),
            lexical_tokens=tuple(
                str(token) for token in item.get("lexical_tokens") or ()
            ),
            provenance_case_ids=tuple(
                str(case_id) for case_id in item.get("provenance_case_ids") or ()
            ),
        )
        for item in payload
    )


def _structuring_signature(config: StructuringConfig) -> dict[str, object]:
    return {
        "sentence_parser_backend": config.sentence_parser_backend,
        "spacy_sentence_model": config.spacy_sentence_model,
        "stanza_sentence_language": config.stanza_sentence_language,
        "gliner_model": config.gliner_model,
        "embedding_model": config.embedding_model,
        "relation_model": config.relation_model,
        "tag_threshold": config.tag_threshold,
        "entity_threshold": config.entity_threshold,
        "relation_threshold": config.relation_threshold,
        "neighbor_count": config.neighbor_count,
        "max_visible_relations": config.max_visible_relations,
        "gliner_batch_size": config.gliner_batch_size,
        "max_sentence_tokens": config.max_sentence_tokens,
    }


def _structured_case_path(case: Case, config: StructuringConfig) -> Path:
    sanitized_context = sanitize_model_facing_context(case.context or "")
    config_hash = _stable_short_hash(_structuring_signature(config))
    context_hash = _text_hash(sanitized_context)
    return (
        _RESOURCE_ROOT
        / "cases"
        / case.case_id
        / f"structured_{config.sentence_parser_backend}_{config_hash}_{context_hash}.json"
    )


def _legacy_structured_case_path(case: Case, config: StructuringConfig) -> Path:
    sanitized_context = sanitize_model_facing_context(case.context or "")
    config_hash = _stable_short_hash(_structuring_signature(config))
    context_hash = _text_hash(sanitized_context)
    return (
        _LEGACY_RESOURCE_ROOT
        / "cases"
        / case.benchmark
        / case.case_id
        / f"structured_{config.sentence_parser_backend}_{config_hash}_{context_hash}.json"
    )


def _corpus_signature(
    source_blocks: tuple[SourceTextBlock, ...],
    document_case_ids: tuple[str, ...],
) -> dict[str, object]:
    return {
        "source_blocks": [
            {
                "title": block.title,
                "text_hash": _text_hash(block.text),
            }
            for block in source_blocks
        ],
        "ordered_case_ids": list(document_case_ids),
    }


def _retrieval_preparation_signature(
    *,
    retrieval_config: RetrievalConfig,
    sentence_parser_backend: str,
    include_graph: bool,
) -> dict[str, object]:
    return {
        **asdict(retrieval_config),
        "sentence_parser_backend": sentence_parser_backend,
        "include_graph": include_graph,
    }


def _retrieval_corpus_dir(
    *,
    source_blocks: tuple[SourceTextBlock, ...],
    document_case_ids: tuple[str, ...],
    retrieval_config: RetrievalConfig,
    sentence_parser_backend: str,
    include_graph: bool,
) -> Path:
    corpus_hash = _stable_short_hash(
        _corpus_signature(source_blocks, document_case_ids)
    )
    config_hash = _stable_short_hash(
        _retrieval_preparation_signature(
            retrieval_config=retrieval_config,
            sentence_parser_backend=sentence_parser_backend,
            include_graph=include_graph,
        )
    )
    graph_tag = "graph" if include_graph else "plain"
    return (
        _RESOURCE_ROOT
        / "corpora"
        / "retrieval"
        / _retrieval_corpus_label(corpus_hash)
        / f"{sentence_parser_backend}_{graph_tag}_{config_hash}"
    )


def _current_retrieval_corpus_dir(
    *,
    source_blocks: tuple[SourceTextBlock, ...],
    document_case_ids: tuple[str, ...],
    retrieval_config: RetrievalConfig,
    sentence_parser_backend: str,
    include_graph: bool,
) -> Path:
    corpus_hash = _stable_short_hash(
        _corpus_signature(source_blocks, document_case_ids)
    )
    config_hash = _stable_short_hash(
        _retrieval_preparation_signature(
            retrieval_config=retrieval_config,
            sentence_parser_backend=sentence_parser_backend,
            include_graph=include_graph,
        )
    )
    graph_tag = "graph" if include_graph else "plain"
    corpus_label = _build_case_collection_label(
        document_case_ids,
        prefix="retrieval",
        suffix_hash=corpus_hash,
    )
    return (
        _RESOURCE_ROOT
        / "corpora"
        / corpus_label
        / "retrieval"
        / f"{sentence_parser_backend}_{graph_tag}_{config_hash}"
    )


def _legacy_retrieval_corpus_dir(
    *,
    source_blocks: tuple[SourceTextBlock, ...],
    document_case_ids: tuple[str, ...],
    retrieval_config: RetrievalConfig,
    sentence_parser_backend: str,
    include_graph: bool,
) -> Path:
    corpus_hash = _stable_short_hash(
        _corpus_signature(source_blocks, document_case_ids)
    )
    config_hash = _stable_short_hash(
        _retrieval_preparation_signature(
            retrieval_config=retrieval_config,
            sentence_parser_backend=sentence_parser_backend,
            include_graph=include_graph,
        )
    )
    graph_tag = "graph" if include_graph else "plain"
    return (
        _LEGACY_RESOURCE_ROOT
        / "corpora"
        / corpus_hash
        / "retrieval"
        / f"{sentence_parser_backend}_{graph_tag}_{config_hash}"
    )


def _summary_artifact_path(
    *,
    ordered_case_ids: tuple[str, ...],
    source_text: str,
    artifact_key: str,
    summary_provider: str,
    summary_model: str,
) -> Path:
    corpus_dir = _summary_corpus_dir(
        ordered_case_ids=ordered_case_ids,
        source_text=source_text,
        artifact_key=artifact_key,
    )
    artifact_name = _summary_artifact_filename(
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    return corpus_dir / artifact_name


def _current_summary_artifact_path(
    *,
    ordered_case_ids: tuple[str, ...],
    source_text: str,
    artifact_key: str,
    summary_provider: str,
    summary_model: str,
) -> Path:
    corpus_hash = _summary_corpus_hash(ordered_case_ids, source_text)
    config_hash = _summary_config_hash(
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    corpus_label = _build_case_collection_label(
        ordered_case_ids,
        prefix="summary",
        suffix_hash=corpus_hash,
    )
    return (
        _RESOURCE_ROOT
        / "corpora"
        / corpus_label
        / "summaries"
        / f"{artifact_key}_{config_hash}.json"
    )


def _legacy_summary_artifact_path(
    *,
    ordered_case_ids: tuple[str, ...],
    source_text: str,
    artifact_key: str,
    summary_provider: str,
    summary_model: str,
) -> Path:
    corpus_hash = _summary_corpus_hash(ordered_case_ids, source_text)
    config_hash = _summary_config_hash(
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    return (
        _LEGACY_RESOURCE_ROOT
        / "corpora"
        / corpus_hash
        / "summaries"
        / f"{artifact_key}_{config_hash}.json"
    )


def get_prepared_resources_root() -> Path:
    """Return the root directory used for reusable prepared resources."""

    return _RESOURCE_ROOT


def load_prepared_structured_case(
    *,
    case: Case,
    config: StructuringConfig,
) -> tuple[tuple[StructuredContextBlock, ...], dict[str, object], Path] | None:
    """Load one persisted structured case resource when it already exists."""

    artifact_path = _structured_case_path(case, config)
    if not artifact_path.exists():
        legacy_path = _legacy_structured_case_path(case, config)
        if not legacy_path.exists():
            return None
        artifact_path = legacy_path
    payload = load_json(artifact_path)
    blocks = structured_blocks_from_payload(payload["blocks"])
    diagnostics = dict(payload.get("diagnostics") or {})
    return blocks, diagnostics, artifact_path


def store_prepared_structured_case(
    *,
    case: Case,
    config: StructuringConfig,
    blocks: tuple[StructuredContextBlock, ...],
    diagnostics: dict[str, object],
) -> Path:
    """Persist one structured case resource for reuse across runs."""

    artifact_path = _structured_case_path(case, config)
    write_json(
        {
            "case_id": case.case_id,
            "benchmark": case.benchmark,
            "structuring_signature": _structuring_signature(config),
            "source_context_hash": _text_hash(
                sanitize_model_facing_context(case.context or "")
            ),
            "blocks": structured_blocks_to_payload(blocks),
            "diagnostics": diagnostics,
        },
        artifact_path,
    )
    return artifact_path


def load_prepared_retrieval_corpus(
    *,
    source_blocks: tuple[SourceTextBlock, ...],
    document_case_ids: tuple[str, ...],
    retrieval_config: RetrievalConfig,
    sentence_parser_backend: str,
    include_graph: bool,
) -> tuple[PreparedRetrievalCorpus, Path] | None:
    """Load one persisted prepared retrieval corpus when it already exists."""

    corpus_dir = _retrieval_corpus_dir(
        source_blocks=source_blocks,
        document_case_ids=document_case_ids,
        retrieval_config=retrieval_config,
        sentence_parser_backend=sentence_parser_backend,
        include_graph=include_graph,
    )
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        current_dir = _current_retrieval_corpus_dir(
            source_blocks=source_blocks,
            document_case_ids=document_case_ids,
            retrieval_config=retrieval_config,
            sentence_parser_backend=sentence_parser_backend,
            include_graph=include_graph,
        )
        current_manifest_path = current_dir / "manifest.json"
        if current_manifest_path.exists():
            corpus_dir = current_dir
            manifest_path = current_manifest_path
        else:
            legacy_dir = _legacy_retrieval_corpus_dir(
                source_blocks=source_blocks,
                document_case_ids=document_case_ids,
                retrieval_config=retrieval_config,
                sentence_parser_backend=sentence_parser_backend,
                include_graph=include_graph,
            )
            legacy_manifest_path = legacy_dir / "manifest.json"
            if not legacy_manifest_path.exists():
                return None
            corpus_dir = legacy_dir
            manifest_path = legacy_manifest_path

    manifest = load_json(manifest_path)
    sentence_chunks = _retrieval_chunks_from_payload(
        manifest["sentence_chunks_payload"]
    )
    hard_chunks = _retrieval_chunks_from_payload(manifest["hard_chunks_payload"])
    restored_source_blocks = _source_blocks_from_payload(
        manifest["source_blocks_payload"]
    )
    restored_document_case_ids = tuple(
        str(case_id) for case_id in manifest.get("document_case_ids") or ()
    )
    if (
        restored_document_case_ids
        and restored_source_blocks
        and len(restored_document_case_ids) == len(restored_source_blocks)
        and all(not chunk.provenance_case_ids for chunk in sentence_chunks)
    ):
        sentence_chunks = tuple(
            RetrievalChunk(
                chunk_id=chunk.chunk_id,
                document_index=chunk.document_index,
                document_title=chunk.document_title,
                text=chunk.text,
                token_count=chunk.token_count,
                sentence_start=chunk.sentence_start,
                sentence_end=chunk.sentence_end,
                lexical_tokens=chunk.lexical_tokens,
                provenance_case_ids=(
                    (restored_document_case_ids[chunk.document_index],)
                    if 0 <= chunk.document_index < len(restored_document_case_ids)
                    else ()
                ),
            )
            for chunk in sentence_chunks
        )
        hard_chunks = tuple(
            RetrievalChunk(
                chunk_id=chunk.chunk_id,
                document_index=chunk.document_index,
                document_title=chunk.document_title,
                text=chunk.text,
                token_count=chunk.token_count,
                sentence_start=chunk.sentence_start,
                sentence_end=chunk.sentence_end,
                lexical_tokens=chunk.lexical_tokens,
                provenance_case_ids=(
                    (restored_document_case_ids[chunk.document_index],)
                    if 0 <= chunk.document_index < len(restored_document_case_ids)
                    else ()
                ),
            )
            for chunk in hard_chunks
        )
    sentence_embeddings = np.load(corpus_dir / "sentence_embeddings.npy")
    hard_embeddings = np.load(corpus_dir / "hard_embeddings.npy")
    graph_blocks = (
        structured_blocks_from_payload(manifest["graph_blocks_payload"])
        if include_graph
        else ()
    )

    sentence_index = (
        build_faiss_index(sentence_embeddings) if len(sentence_chunks) else None
    )
    hard_index = build_faiss_index(hard_embeddings) if len(hard_chunks) else None
    sentence_bm25 = _BM25Scorer(
        [list(chunk.lexical_tokens) for chunk in sentence_chunks],
        k1=retrieval_config.bm25_k1,
        b=retrieval_config.bm25_b,
    )
    hard_bm25 = _BM25Scorer(
        [list(chunk.lexical_tokens) for chunk in hard_chunks],
        k1=retrieval_config.bm25_k1,
        b=retrieval_config.bm25_b,
    )
    graph_network = None
    graph_budget_blocks = {}
    if include_graph and graph_blocks:
        graph_network, graph_budget_blocks = build_runtime_graph_artifacts(
            graph_blocks,
            config=retrieval_config,
        )
    diagnostics = dict(manifest.get("diagnostics") or {})
    counts = dict(diagnostics.get("counts") or {})
    if "source_case_count" not in counts:
        counts["source_case_count"] = len(restored_document_case_ids)
    diagnostics["counts"] = counts

    return (
        PreparedRetrievalCorpus(
            source_blocks=restored_source_blocks,
            sentence_parser_backend=sentence_parser_backend,
            sentence_chunks=sentence_chunks,
            hard_chunks=hard_chunks,
            sentence_embeddings=sentence_embeddings,
            hard_embeddings=hard_embeddings,
            sentence_index=sentence_index,
            hard_index=hard_index,
            sentence_bm25=sentence_bm25,
            hard_bm25=hard_bm25,
            graph_blocks=graph_blocks,
            graph_network=graph_network,
            graph_budget_blocks=graph_budget_blocks,
            diagnostics=diagnostics,
            config=retrieval_config,
            document_case_ids=restored_document_case_ids,
        ),
        corpus_dir,
    )


def store_prepared_retrieval_corpus(
    *,
    prepared_corpus: PreparedRetrievalCorpus,
    include_graph: bool,
) -> Path:
    """Persist one prepared retrieval corpus for reuse across runs."""

    corpus_dir = _retrieval_corpus_dir(
        source_blocks=prepared_corpus.source_blocks,
        document_case_ids=prepared_corpus.document_case_ids,
        retrieval_config=prepared_corpus.config,
        sentence_parser_backend=prepared_corpus.sentence_parser_backend,
        include_graph=include_graph,
    )
    corpus_dir.mkdir(parents=True, exist_ok=True)

    np.save(corpus_dir / "sentence_embeddings.npy", prepared_corpus.sentence_embeddings)
    np.save(corpus_dir / "hard_embeddings.npy", prepared_corpus.hard_embeddings)
    write_json(
        {
            "sentence_parser_backend": prepared_corpus.sentence_parser_backend,
            "include_graph": include_graph,
            "retrieval_signature": _retrieval_preparation_signature(
                retrieval_config=prepared_corpus.config,
                sentence_parser_backend=prepared_corpus.sentence_parser_backend,
                include_graph=include_graph,
            ),
            "document_case_ids": list(prepared_corpus.document_case_ids),
            "source_blocks_payload": _source_blocks_to_payload(
                prepared_corpus.source_blocks
            ),
            "sentence_chunks_payload": _retrieval_chunks_to_payload(
                prepared_corpus.sentence_chunks
            ),
            "hard_chunks_payload": _retrieval_chunks_to_payload(
                prepared_corpus.hard_chunks
            ),
            "graph_blocks_payload": (
                structured_blocks_to_payload(prepared_corpus.graph_blocks)
                if include_graph
                else []
            ),
            "diagnostics": prepared_corpus.diagnostics,
        },
        corpus_dir / "manifest.json",
    )
    return corpus_dir


def load_prepared_summary_artifact(
    *,
    ordered_case_ids: tuple[str, ...],
    source_text: str,
    artifact_key: str,
    summary_provider: str,
    summary_model: str,
) -> tuple[dict[str, object], Path] | None:
    """Load one persisted global summary artifact when it already exists."""

    artifact_path = _summary_artifact_path(
        ordered_case_ids=ordered_case_ids,
        source_text=source_text,
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    if not artifact_path.exists():
        current_path = _current_summary_artifact_path(
            ordered_case_ids=ordered_case_ids,
            source_text=source_text,
            artifact_key=artifact_key,
            summary_provider=summary_provider,
            summary_model=summary_model,
        )
        if current_path.exists():
            artifact_path = current_path
        else:
            legacy_path = _legacy_summary_artifact_path(
                ordered_case_ids=ordered_case_ids,
                source_text=source_text,
                artifact_key=artifact_key,
                summary_provider=summary_provider,
                summary_model=summary_model,
            )
            if not legacy_path.exists():
                return None
            artifact_path = legacy_path
    payload = load_json(artifact_path)
    diagnostics = dict(payload.get("diagnostics") or {})
    summary_status = diagnostics.get("summary_status")
    effective_summary_depth = diagnostics.get("effective_summary_depth")
    if summary_status == "not_summarized" and int(effective_summary_depth or 0) <= 0:
        return None
    return {
        "summary_text": str(payload.get("summary_text") or ""),
        "diagnostics": diagnostics,
    }, artifact_path


def store_prepared_summary_artifact(
    *,
    ordered_case_ids: tuple[str, ...],
    source_text: str,
    artifact_key: str,
    summary_provider: str,
    summary_model: str,
    summary_text: str,
    diagnostics: dict[str, object],
) -> Path:
    """Persist one global summary artifact for reuse across runs."""

    artifact_path = _summary_artifact_path(
        ordered_case_ids=ordered_case_ids,
        source_text=source_text,
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    write_json(
        {
            "artifact_key": artifact_key,
            "summary_provider": summary_provider,
            "summary_model": summary_model,
            "summary_text": summary_text,
            "diagnostics": diagnostics,
        },
        artifact_path,
    )
    corpus_dir = artifact_path.parent
    artifact_files = tuple(
        sorted(
            path.name
            for path in corpus_dir.glob("*.json")
            if path.name != "manifest.json"
        )
    )
    write_json(
        _summary_corpus_manifest_payload(
            ordered_case_ids=ordered_case_ids,
            source_text=source_text,
            artifact_key=artifact_key,
            artifact_files=artifact_files,
        ),
        corpus_dir / "manifest.json",
    )
    return artifact_path
