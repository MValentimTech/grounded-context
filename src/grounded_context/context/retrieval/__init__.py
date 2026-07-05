"""Public retrieval-corpus preparation and query-time retrieval entrypoints."""

from .chunks import RetrievalChunk
from .corpus import PreparedRetrievalCorpus, RetrievedContext, prepare_retrieval_corpus
from .engine import (
    retrieve_hybrid_hard_chunks,
    retrieve_hybrid_semantic_logical_graph,
    retrieve_hybrid_sentence_neighbors,
    retrieve_semantic_hard_chunks,
    retrieve_semantic_logical_graph,
    retrieve_semantic_sentence_neighbors,
)
from .graph import GraphEdge, GraphRankedBlock
from .ranking import ScoredChunk

__all__ = [
    "GraphEdge",
    "GraphRankedBlock",
    "PreparedRetrievalCorpus",
    "RetrievalChunk",
    "RetrievedContext",
    "ScoredChunk",
    "prepare_retrieval_corpus",
    "retrieve_hybrid_hard_chunks",
    "retrieve_hybrid_semantic_logical_graph",
    "retrieve_hybrid_sentence_neighbors",
    "retrieve_semantic_hard_chunks",
    "retrieve_semantic_logical_graph",
    "retrieve_semantic_sentence_neighbors",
]
