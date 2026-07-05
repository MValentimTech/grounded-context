"""Configuration for retrieval-specific defaults and environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_RETRIEVAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_HARD_CHUNK_TOKENS = 120
DEFAULT_HARD_CHUNK_OVERLAP_TOKENS = 24
DEFAULT_SENTENCE_NEIGHBOR_WINDOW = 1
DEFAULT_RETRIEVAL_TOP_K = 6
DEFAULT_HYBRID_CANDIDATE_POOL = 12
DEFAULT_HYBRID_SEMANTIC_WEIGHT = 0.8
DEFAULT_HYBRID_LEXICAL_WEIGHT = 0.2
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_GRAPH_SEED_LIMIT = 1
DEFAULT_GRAPH_MAX_HOPS = 2
DEFAULT_GRAPH_STRONG_EDGE_THRESHOLD = 0.78
DEFAULT_GRAPH_STRONG_PATH_THRESHOLD = 0.68
DEFAULT_GRAPH_HOP_DECAY = 0.85
DEFAULT_GRAPH_SEMANTIC_WEIGHT = 0.45
DEFAULT_GRAPH_RELATION_WEIGHT = 0.45
DEFAULT_GRAPH_ENTITY_WEIGHT = 0.10


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration that governs retrieval chunking, ranking, and graph expansion."""

    embedding_model: str = DEFAULT_RETRIEVAL_EMBEDDING_MODEL
    hard_chunk_tokens: int = DEFAULT_HARD_CHUNK_TOKENS
    hard_chunk_overlap_tokens: int = DEFAULT_HARD_CHUNK_OVERLAP_TOKENS
    sentence_neighbor_window: int = DEFAULT_SENTENCE_NEIGHBOR_WINDOW
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    hybrid_candidate_pool: int = DEFAULT_HYBRID_CANDIDATE_POOL
    hybrid_semantic_weight: float = DEFAULT_HYBRID_SEMANTIC_WEIGHT
    hybrid_lexical_weight: float = DEFAULT_HYBRID_LEXICAL_WEIGHT
    bm25_k1: float = DEFAULT_BM25_K1
    bm25_b: float = DEFAULT_BM25_B
    graph_seed_limit: int = DEFAULT_GRAPH_SEED_LIMIT
    graph_max_hops: int = DEFAULT_GRAPH_MAX_HOPS
    graph_strong_edge_threshold: float = DEFAULT_GRAPH_STRONG_EDGE_THRESHOLD
    graph_strong_path_threshold: float = DEFAULT_GRAPH_STRONG_PATH_THRESHOLD
    graph_hop_decay: float = DEFAULT_GRAPH_HOP_DECAY
    graph_semantic_weight: float = DEFAULT_GRAPH_SEMANTIC_WEIGHT
    graph_relation_weight: float = DEFAULT_GRAPH_RELATION_WEIGHT
    graph_entity_weight: float = DEFAULT_GRAPH_ENTITY_WEIGHT


def load_retrieval_config() -> RetrievalConfig:
    """Load retrieval configuration from environment variables."""

    return RetrievalConfig(
        embedding_model=os.getenv(
            "RETRIEVAL_EMBEDDING_MODEL",
            DEFAULT_RETRIEVAL_EMBEDDING_MODEL,
        ),
        hard_chunk_tokens=int(
            os.getenv("RETRIEVAL_HARD_CHUNK_TOKENS", str(DEFAULT_HARD_CHUNK_TOKENS))
        ),
        hard_chunk_overlap_tokens=int(
            os.getenv(
                "RETRIEVAL_HARD_CHUNK_OVERLAP_TOKENS",
                str(DEFAULT_HARD_CHUNK_OVERLAP_TOKENS),
            )
        ),
        sentence_neighbor_window=int(
            os.getenv(
                "RETRIEVAL_SENTENCE_NEIGHBOR_WINDOW",
                str(DEFAULT_SENTENCE_NEIGHBOR_WINDOW),
            )
        ),
        retrieval_top_k=int(
            os.getenv("RETRIEVAL_TOP_K", str(DEFAULT_RETRIEVAL_TOP_K))
        ),
        hybrid_candidate_pool=int(
            os.getenv(
                "RETRIEVAL_HYBRID_CANDIDATE_POOL",
                str(DEFAULT_HYBRID_CANDIDATE_POOL),
            )
        ),
        hybrid_semantic_weight=float(
            os.getenv(
                "RETRIEVAL_HYBRID_SEMANTIC_WEIGHT",
                str(DEFAULT_HYBRID_SEMANTIC_WEIGHT),
            )
        ),
        hybrid_lexical_weight=float(
            os.getenv(
                "RETRIEVAL_HYBRID_LEXICAL_WEIGHT",
                str(DEFAULT_HYBRID_LEXICAL_WEIGHT),
            )
        ),
        bm25_k1=float(os.getenv("RETRIEVAL_BM25_K1", str(DEFAULT_BM25_K1))),
        bm25_b=float(os.getenv("RETRIEVAL_BM25_B", str(DEFAULT_BM25_B))),
        graph_seed_limit=int(
            os.getenv("RETRIEVAL_GRAPH_SEED_LIMIT", str(DEFAULT_GRAPH_SEED_LIMIT))
        ),
        graph_max_hops=int(
            os.getenv("RETRIEVAL_GRAPH_MAX_HOPS", str(DEFAULT_GRAPH_MAX_HOPS))
        ),
        graph_strong_edge_threshold=float(
            os.getenv(
                "RETRIEVAL_GRAPH_STRONG_EDGE_THRESHOLD",
                str(DEFAULT_GRAPH_STRONG_EDGE_THRESHOLD),
            )
        ),
        graph_strong_path_threshold=float(
            os.getenv(
                "RETRIEVAL_GRAPH_STRONG_PATH_THRESHOLD",
                str(DEFAULT_GRAPH_STRONG_PATH_THRESHOLD),
            )
        ),
        graph_hop_decay=float(
            os.getenv("RETRIEVAL_GRAPH_HOP_DECAY", str(DEFAULT_GRAPH_HOP_DECAY))
        ),
        graph_semantic_weight=float(
            os.getenv(
                "RETRIEVAL_GRAPH_SEMANTIC_WEIGHT",
                str(DEFAULT_GRAPH_SEMANTIC_WEIGHT),
            )
        ),
        graph_relation_weight=float(
            os.getenv(
                "RETRIEVAL_GRAPH_RELATION_WEIGHT",
                str(DEFAULT_GRAPH_RELATION_WEIGHT),
            )
        ),
        graph_entity_weight=float(
            os.getenv(
                "RETRIEVAL_GRAPH_ENTITY_WEIGHT",
                str(DEFAULT_GRAPH_ENTITY_WEIGHT),
            )
        ),
    )
