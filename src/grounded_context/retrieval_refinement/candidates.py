"""Candidate grids used by parser comparison and graph tuning."""

from __future__ import annotations

from dataclasses import dataclass

from grounded_context.scenarios.specs import ContextStrategySpec, ScenarioSpec


PARSER_COMPARISON_SCENARIOS = (
    (
        "instruction_structured_semantic_retrieval_sentence_window_neighbors",
        "retrieval_standard",
        "semantic_sentence_window_neighbors",
    ),
    (
        "instruction_structured_hybrid_retrieval_sentence_window_neighbors",
        "retrieval_standard",
        "hybrid_sentence_window_neighbors",
    ),
)
GRAPH_TUNING_SCENARIOS = (
    (
        "instruction_structured_semantic_logical_graph_retrieval",
        "retrieval_logical_semantic_graph",
        "semantic_logical_graph_retrieval",
    ),
    (
        "instruction_structured_hybrid_semantic_logical_graph_retrieval",
        "retrieval_logical_semantic_graph",
        "hybrid_semantic_logical_graph_retrieval",
    ),
)
GRAPH_METHOD_NAMES = frozenset(
    {
        "semantic_logical_graph_retrieval",
        "hybrid_semantic_logical_graph_retrieval",
    }
)
__all__ = [
    "GRAPH_METHOD_NAMES",
    "RefinementCandidate",
    "build_graph_tuning_candidates",
    "build_parser_comparison_candidates",
]


@dataclass(frozen=True)
class RefinementCandidate:
    """One retrieval-refinement candidate evaluated over a reserved subset."""

    candidate_id: str
    phase: str
    scenario_specs: tuple[ScenarioSpec, ...]
    retrieval_overrides: dict[str, object]

    @property
    def scenario_names(self) -> tuple[str, ...]:
        """Return the ordered scenario names exposed by this candidate."""

        return tuple(spec.name for spec in self.scenario_specs)


def _build_refinement_scenario_spec(
    scenario_name: str,
    analysis_group: str,
    retrieval_method: str,
    *,
    parser_backend: str,
) -> ScenarioSpec:
    """Build one parser-specific refinement scenario without polluting the main catalog."""

    return ScenarioSpec(
        name=f"{scenario_name}_{parser_backend}",
        analysis_group=analysis_group,
        system_instruction_style="structured",
        context_strategy=ContextStrategySpec(
            kind="retrieval",
            retrieval_method=retrieval_method,
            sentence_parser_backend=parser_backend,
        ),
    )


def build_parser_comparison_candidates(
    parser_backends: tuple[str, ...],
) -> tuple[RefinementCandidate, ...]:
    """Build the parser-comparison candidates for the selected backends."""

    candidates: list[RefinementCandidate] = []
    for parser_backend in parser_backends:
        scenario_specs = tuple(
            _build_refinement_scenario_spec(
                scenario_name,
                analysis_group,
                retrieval_method,
                parser_backend=parser_backend,
            )
            for scenario_name, analysis_group, retrieval_method in PARSER_COMPARISON_SCENARIOS
        )
        candidates.append(
            RefinementCandidate(
                candidate_id=f"parser_comparison_{parser_backend}",
                phase="parser_comparison",
                scenario_specs=scenario_specs,
                retrieval_overrides={},
            )
        )
    return tuple(candidates)


def build_graph_tuning_candidates(
    *,
    parser_backend: str,
    retrieval_top_k_values: tuple[int, ...],
    graph_seed_limit_values: tuple[int, ...],
    graph_max_hops_values: tuple[int, ...],
    graph_strong_edge_threshold_values: tuple[float, ...],
    graph_strong_path_threshold_values: tuple[float, ...],
) -> tuple[RefinementCandidate, ...]:
    """Build the graph-tuning candidate grid for one selected parser."""

    scenario_specs = tuple(
        _build_refinement_scenario_spec(
            scenario_name,
            analysis_group,
            retrieval_method,
            parser_backend=parser_backend,
        )
        for scenario_name, analysis_group, retrieval_method in GRAPH_TUNING_SCENARIOS
    )
    candidates: list[RefinementCandidate] = []

    for retrieval_top_k in retrieval_top_k_values:
        for graph_seed_limit in graph_seed_limit_values:
            for graph_max_hops in graph_max_hops_values:
                for graph_strong_edge_threshold in graph_strong_edge_threshold_values:
                    for graph_strong_path_threshold in graph_strong_path_threshold_values:
                        candidate_id = (
                            f"topk{retrieval_top_k:02d}_"
                            f"seeds{graph_seed_limit:02d}_"
                            f"hops{graph_max_hops:02d}_"
                            f"edge{int(round(graph_strong_edge_threshold * 100)):02d}_"
                            f"path{int(round(graph_strong_path_threshold * 100)):02d}"
                        )
                        candidates.append(
                            RefinementCandidate(
                                candidate_id=candidate_id,
                                phase="graph_tuning",
                                scenario_specs=scenario_specs,
                                retrieval_overrides={
                                    "retrieval_top_k": retrieval_top_k,
                                    "graph_seed_limit": graph_seed_limit,
                                    "graph_max_hops": graph_max_hops,
                                    "graph_strong_edge_threshold": (
                                        graph_strong_edge_threshold
                                    ),
                                    "graph_strong_path_threshold": (
                                        graph_strong_path_threshold
                                    ),
                                },
                            )
                        )

    return tuple(candidates)
