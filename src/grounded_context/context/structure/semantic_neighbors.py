"""Semantic-neighbor search used by structured-context workflows."""

from __future__ import annotations

from grounded_context.context.shared.semantic_models import (
    build_faiss_index,
    load_sentence_transformer,
    normalize_matrix,
    resolve_model_device,
)

from .schema import NeighborCandidate, StructuredContextBlock


class SemanticNeighborFinder:
    """Find semantically close candidate blocks."""

    def __init__(self, *, model_name: str, neighbor_count: int) -> None:
        self.model_name = model_name
        self.neighbor_count = neighbor_count

    def find_neighbors(
        self,
        blocks: tuple[StructuredContextBlock, ...],
    ) -> dict[str, tuple[NeighborCandidate, ...]]:
        if len(blocks) < 2:
            return {}

        embeddings = _encode_blocks(blocks, model_name=self.model_name)
        index = build_faiss_index(embeddings)
        search_k = min(self.neighbor_count + 1, len(blocks))
        distances, indices = index.search(embeddings, search_k)

        block_ids = [block.block_id for block in blocks]
        neighbors: dict[str, tuple[NeighborCandidate, ...]] = {}
        for row_index, block_id in enumerate(block_ids):
            candidates: list[NeighborCandidate] = []
            for score, candidate_index in zip(distances[row_index], indices[row_index]):
                target_block_id = block_ids[candidate_index]
                if target_block_id == block_id:
                    continue
                candidates.append(
                    NeighborCandidate(
                        target_block_id=target_block_id,
                        score=float(score),
                    )
                )
            neighbors[block_id] = tuple(candidates[: self.neighbor_count])

        return neighbors

    def score_centrality(
        self,
        blocks: tuple[StructuredContextBlock, ...],
    ) -> dict[str, float]:
        if not blocks:
            return {}

        embeddings = _encode_blocks(blocks, model_name=self.model_name)
        centroid = embeddings.mean(axis=0)
        centroid = normalize_matrix(centroid.reshape(1, -1))[0]
        scores = embeddings @ centroid
        return {
            block.block_id: float(score)
            for block, score in zip(blocks, scores, strict=True)
        }

    def describe_runtime(self) -> dict[str, object]:
        model = load_sentence_transformer(self.model_name)
        return {"model": self.model_name, "device": resolve_model_device(model)}


def _encode_blocks(
    blocks: tuple[StructuredContextBlock, ...],
    *,
    model_name: str,
):
    model = load_sentence_transformer(model_name)
    embeddings = model.encode(
        [block.text for block in blocks],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embeddings.astype("float32")
