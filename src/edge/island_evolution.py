from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from .lineage import Lineage, Reproduction
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


Genome = dict[str, object]
BehaviourDescriptor = dict[str, object]
Evaluation = tuple[float, BehaviourDescriptor]
Evaluator = Callable[[Genome], Evaluation]
Reproducer = Callable[[Genome, Genome, np.random.Generator], Genome | Reproduction]


@dataclass(frozen=True)
class IslandEvolutionConfig:
    islands: int = 4
    population_per_island: int = 32
    elite_count: int = 2
    tournament_size: int = 3
    migration_interval: int = 10
    migrants_per_island: int = 2
    archive_capacity: int = 256
    novelty_weight: float = 0.25
    minimum_family_elites: int = 2
    niche_elite_slots: int = 0
    lineage_telemetry: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.lineage_telemetry, bool):
            raise ValueError("lineage_telemetry must be boolean")
        if self.islands < 2:
            raise ValueError("islands must be at least 2")
        if self.population_per_island < 4:
            raise ValueError("population_per_island must be at least 4")
        if not 1 <= self.elite_count < self.population_per_island:
            raise ValueError("elite_count must be between 1 and population_per_island - 1")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")
        if self.migration_interval < 1 or self.migrants_per_island < 1:
            raise ValueError("migration settings must be positive")
        if self.archive_capacity < 1:
            raise ValueError("archive_capacity must be positive")
        if not 0.0 <= self.novelty_weight <= 1.0:
            raise ValueError("novelty_weight must be between 0 and 1")
        if self.minimum_family_elites < 0:
            raise ValueError("minimum_family_elites must be non-negative")
        if (not isinstance(self.niche_elite_slots, int) or isinstance(self.niche_elite_slots, bool)
                or not 0 <= self.niche_elite_slots <= self.population_per_island // 4):
            raise ValueError("niche_elite_slots must not exceed a quarter of the island")


@dataclass
class IslandEvolutionResult:
    generation: int
    islands: list[list[Genome]]
    history: list[dict[str, object]]
    best_genome: Genome
    best_fitness: float
    runtime_metrics: list[dict[str, float | int]]


def _config_payload(config: IslandEvolutionConfig) -> dict[str, object]:
    return {
        "islands": config.islands,
        "population_per_island": config.population_per_island,
        "elite_count": config.elite_count,
        "tournament_size": config.tournament_size,
        "migration_interval": config.migration_interval,
        "migrants_per_island": config.migrants_per_island,
        "archive_capacity": config.archive_capacity,
        "novelty_weight": config.novelty_weight,
        "minimum_family_elites": config.minimum_family_elites,
        **({"niche_elite_slots": config.niche_elite_slots, "niche_version": 1}
           if config.niche_elite_slots else {}),
        **({"lineage_version": 1} if config.lineage_telemetry else {}),
    }


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _summarize_other_structures(
    rows: list[dict[str, object]],
    *,
    limit: int = 8,
) -> dict[str, object]:
    """Summarize structural archetypes for genomes classified as other."""
    archetypes: dict[str, dict[str, object]] = {}
    motif_counts: dict[str, int] = {}
    unclassified = 0
    for row in rows:
        descriptor = row["descriptor"]
        if "other" not in descriptor["families"]:
            continue
        structure = descriptor.get("structure")
        if not isinstance(structure, dict):
            continue
        unclassified += 1
        motifs = list(structure.get("motifs", []))
        for motif in motifs:
            motif_counts[motif] = motif_counts.get(motif, 0) + 1
        fingerprint = str(structure["fingerprint"])
        item = archetypes.setdefault(
            fingerprint,
            {
                "fingerprint": fingerprint,
                "count": 0,
                "long_nodes": int(structure["long_nodes"]),
                "short_nodes": int(structure["short_nodes"]),
                "long_depth": int(structure["long_depth"]),
                "short_depth": int(structure["short_depth"]),
                "operator_counts": structure["operator_counts"],
                "features": structure["features"],
                "lookbacks": structure["lookbacks"],
                "long_only_features": structure["long_only_features"],
                "short_only_features": structure["short_only_features"],
                "motifs": motifs,
                "long_motifs": structure.get("long_motifs", []),
                "short_motifs": structure.get("short_motifs", []),
            },
        )
        item["count"] = int(item["count"]) + 1
    ranked = sorted(
        archetypes.values(),
        key=lambda item: (-int(item["count"]), str(item["fingerprint"])),
    )
    return {
        "unclassified_genomes": unclassified,
        "distinct_archetypes": len(archetypes),
        "motif_population_counts": dict(sorted(motif_counts.items())),
        "top_archetypes": ranked[:limit],
    }


def _strategy_family_class(families: set[str]) -> str:
    """Return one mutually exclusive class for a genome's family labels."""
    recognized = families - {
        "hybrid", "hybrid_or_other", "other", "random_fallback"
    }
    if "hybrid" in families or len(recognized) > 1:
        return "hybrid"
    if len(recognized) == 1:
        return next(iter(recognized))
    if "random_fallback" in families:
        return "random_fallback"
    return "other"


def _summarize_population_motifs(
    rows: list[dict[str, object]],
) -> dict[str, object]:
    """Count structural motifs across every genome and exclusive family class."""
    motif_counts: dict[str, int] = {}
    class_motif_counts: dict[str, dict[str, int]] = {}
    genomes_with_structure = 0
    for row in rows:
        descriptor = row["descriptor"]
        strategy_class = _strategy_family_class(set(descriptor["families"]))
        structure = descriptor.get("structure")
        if not isinstance(structure, dict):
            continue
        genomes_with_structure += 1
        motifs = sorted(set(structure.get("motifs", [])))
        class_counts = class_motif_counts.setdefault(strategy_class, {})
        for motif in motifs:
            motif_counts[motif] = motif_counts.get(motif, 0) + 1
            class_counts[motif] = class_counts.get(motif, 0) + 1
    return {
        "population_size": len(rows),
        "genomes_with_structure": genomes_with_structure,
        "motif_population_counts": dict(sorted(motif_counts.items())),
        "motif_by_strategy_family_class_population_counts": {
            strategy_class: dict(sorted(counts.items()))
            for strategy_class, counts in sorted(class_motif_counts.items())
        },
    }


def _rank(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.ones(len(values), dtype=float)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = (start + end - 1) / 2.0
        ranks[order[start:end]] = average_rank / (len(values) - 1)
        start = end
    return ranks


def _validate_descriptor(descriptor: BehaviourDescriptor) -> BehaviourDescriptor:
    required = {"rates", "trades", "signal_fingerprint", "behaviour_fingerprint", "families"}
    if (
        not isinstance(descriptor, dict)
        or not required.issubset(descriptor)
        or set(descriptor) - (required | {"structure", "niche_scores"})
    ):
        raise ValueError("Behaviour descriptor has an invalid schema")
    rates = descriptor["rates"]
    trades = descriptor["trades"]
    signal_fingerprint = descriptor["signal_fingerprint"]
    behaviour_fingerprint = descriptor["behaviour_fingerprint"]
    families = descriptor["families"]
    structure = descriptor.get("structure")
    if structure is not None:
        structure_fields = {
            "fingerprint", "long_nodes", "short_nodes", "long_depth",
            "short_depth", "operator_counts", "features", "lookbacks",
            "long_only_features", "short_only_features",
            "long_motifs", "short_motifs", "motifs",
        }
        if (
            not isinstance(structure, dict)
            or set(structure) != structure_fields
            or not isinstance(structure.get("fingerprint"), str)
            or not structure["fingerprint"]
            or any(
                not isinstance(structure.get(field), int)
                or isinstance(structure.get(field), bool)
                or structure[field] < 1
                for field in ("long_nodes", "short_nodes", "long_depth", "short_depth")
            )
            or not isinstance(structure.get("operator_counts"), dict)
            or set(structure["operator_counts"]) != {"long", "short"}
            or any(
                not isinstance(structure["operator_counts"][side], dict)
                or any(
                    not isinstance(name, str) or not isinstance(count, int) or count < 1
                    for name, count in structure["operator_counts"][side].items()
                )
                for side in ("long", "short")
            )
            or any(
                not isinstance(structure.get(field), list)
                or any(not isinstance(value, str) for value in structure[field])
                for field in ("features", "long_only_features", "short_only_features", "long_motifs", "short_motifs", "motifs")
            )
            or not isinstance(structure.get("lookbacks"), list)
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 1
                for value in structure["lookbacks"]
            )
        ):
            raise ValueError("Behaviour descriptor contains invalid structure diagnostics")
        _json_copy(structure)
    if (
        not isinstance(rates, list)
        or not rates
        or not np.isfinite(np.asarray(rates, dtype=float)).all()
        or not isinstance(trades, list)
        or any(not isinstance(item, str) or not item for item in trades)
        or len(set(trades)) != len(trades)
        or not isinstance(signal_fingerprint, str)
        or not signal_fingerprint
        or not isinstance(behaviour_fingerprint, str)
        or not behaviour_fingerprint
        or not isinstance(families, list)
        or any(not isinstance(item, str) or not item for item in families)
    ):
        raise ValueError("Behaviour descriptor contains invalid rates or trade events")
    result = {"rates": list(map(float, rates)), "trades": sorted(trades), "signal_fingerprint": signal_fingerprint, "behaviour_fingerprint": behaviour_fingerprint, "families": sorted(set(families))}
    if structure is not None:
        result["structure"] = _json_copy(structure)
    if "niche_scores" in descriptor:
        scores = descriptor["niche_scores"]
        if not isinstance(scores, dict) or any(
            not isinstance(k, str) or not k or not isinstance(v, (int, float))
            or isinstance(v, bool) or not np.isfinite(v) or v <= 0
            for k, v in scores.items()
        ):
            raise ValueError("Invalid niche scores")
        result["niche_scores"] = dict(sorted(scores.items()))
    return result


def _descriptor_distance(first: BehaviourDescriptor, second: BehaviourDescriptor) -> float:
    """Combine coarse signal-rate distance with exact directional trade Jaccard distance."""
    first = _validate_descriptor(first)
    second = _validate_descriptor(second)
    if first["behaviour_fingerprint"] == second["behaviour_fingerprint"]:
        return 0.0
    first_rates = np.asarray(first["rates"], dtype=float)
    second_rates = np.asarray(second["rates"], dtype=float)
    if first_rates.shape != second_rates.shape:
        raise ValueError("Behaviour descriptor rate dimensions do not match")
    rate_distance = float(np.mean(np.abs(first_rates - second_rates)))
    first_trades = set(first["trades"])
    second_trades = set(second["trades"])
    union = first_trades | second_trades
    if not union:
        trade_distance = 0.0
    else:
        trade_distance = 1.0 - len(first_trades & second_trades) / len(union)
    return 0.35 * rate_distance + 0.65 * trade_distance


def _novelty_scores(
    descriptors: list[BehaviourDescriptor],
    archive: list[BehaviourDescriptor],
    *,
    neighbours: int = 5,
) -> np.ndarray:
    if not descriptors:
        raise ValueError("At least one behaviour descriptor is required")
    current = [_validate_descriptor(item) for item in descriptors]
    archived = [_validate_descriptor(item) for item in archive]
    rate_size = len(current[0]["rates"])
    if any(len(item["rates"]) != rate_size for item in current + archived):
        raise ValueError("Behaviour archive descriptor dimensions do not match")
    reference = current + archived
    rate_vectors = [np.asarray(item["rates"], dtype=float) for item in reference]
    trade_sets = [set(item["trades"]) for item in reference]
    behaviour_ids = [str(item["behaviour_fingerprint"]) for item in reference]
    scores = np.zeros(len(current), dtype=float)
    for index in range(len(current)):
        distances = []
        for other_index in range(len(reference)):
            if other_index == index:
                continue
            if behaviour_ids[index] == behaviour_ids[other_index]:
                distances.append(0.0)
                continue
            rate_distance = float(np.mean(np.abs(
                rate_vectors[index] - rate_vectors[other_index]
            )))
            first_trades = trade_sets[index]
            second_trades = trade_sets[other_index]
            union_size = len(first_trades | second_trades)
            trade_distance = (
                0.0 if union_size == 0
                else 1.0 - len(first_trades & second_trades) / union_size
            )
            distances.append(0.35 * rate_distance + 0.65 * trade_distance)
        if distances:
            count = min(neighbours, len(distances))
            scores[index] = float(np.mean(np.partition(distances, count - 1)[:count]))
    return scores


def _select_diverse_rows(
    rows: list[dict[str, object]],
    count: int,
) -> list[dict[str, object]]:
    """Greedily select migrants with low pairwise behavioural overlap."""
    if count <= 0 or not rows:
        return []
    remaining = sorted(
        rows,
        key=lambda row: float(row["novelty"]),
        reverse=True,
    )
    selected = [remaining.pop(0)]
    while remaining and len(selected) < count:
        best_index = max(
            range(len(remaining)),
            key=lambda index: min(
                _descriptor_distance(
                    remaining[index]["descriptor"], chosen["descriptor"]
                )
                for chosen in selected
            ),
        )
        selected.append(remaining.pop(best_index))
    return selected


def _fingerprint(genome: Genome) -> str:
    encoded = json.dumps(genome, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def run_island_evolution(
    initial_populations: list[list[Genome]] | None,
    *,
    evaluate: Evaluator,
    reproduce: Reproducer,
    config: IslandEvolutionConfig,
    seed: int,
    generations: int,
    checkpoint_path: str | Path,
    run_signature: str,
    resume: bool = False,
) -> IslandEvolutionResult:
    """Run resumable island evolution with trade-overlap novelty and ring migration.

    generations is the total target generation, including work already saved.
    The evaluator must use training data only; validation and final-test data
    are deliberately outside this runtime's interface.
    """
    if generations < 1:
        raise ValueError("generations must be at least one")
    checkpoint = Path(checkpoint_path)
    expected_config = _config_payload(config)

    if resume:
        state = load_training_checkpoint(checkpoint, expected_run_signature=run_signature)
        runtime_state = state["rng_state"]
        if runtime_state.get("runtime") != "island_evolution_v4":
            raise ValueError("Checkpoint does not contain compatible island-evolution state")
        if runtime_state.get("config") != expected_config:
            raise ValueError("Checkpoint evolution configuration does not match")
        islands = state["population"]
        archives = runtime_state["archives"]
        rngs = []
        for rng_state in runtime_state["island_rng_states"]:
            rng = np.random.default_rng()
            rng.bit_generator.state = rng_state
            rngs.append(rng)
        generation = int(state["generation"])
        history = list(state["history"])
        if len(islands) != config.islands or len(archives) != config.islands:
            raise ValueError("Checkpoint island count does not match configuration")
        for archive in archives:
            for descriptor in archive:
                _validate_descriptor(descriptor)
    else:
        if initial_populations is None or len(initial_populations) != config.islands:
            raise ValueError("Provide one initial population per island")
        if any(len(population) != config.population_per_island for population in initial_populations):
            raise ValueError("Every initial island must match population_per_island")
        islands = [[_json_copy(genome) for genome in population] for population in initial_populations]
        archives: list[list[BehaviourDescriptor]] = [[] for _ in range(config.islands)]
        seed_sequence = np.random.SeedSequence(seed)
        rngs = [np.random.default_rng(child) for child in seed_sequence.spawn(config.islands)]
        generation = 0
        history: list[dict[str, object]] = []

    lineage = None
    if config.lineage_telemetry:
        lineage = (Lineage.restore(runtime_state.get("lineage"), config.islands, config.population_per_island)
                   if resume else Lineage.founders(config.islands, config.population_per_island))

    evaluation_cache: dict[str, Evaluation] = {}
    runtime_metrics: list[dict[str, float | int]] = []
    phase_stats: dict[str, float | int] = {}

    def cached_evaluation(genome: Genome) -> Evaluation:
        key = _fingerprint(genome)
        if key not in evaluation_cache:
            evaluation_started = time.perf_counter()
            fitness_value, descriptor_value = evaluate(_json_copy(genome))
            phase_stats["evaluation_seconds"] = float(phase_stats.get("evaluation_seconds", 0.0)) + (time.perf_counter() - evaluation_started)
            phase_stats["evaluator_calls"] = int(phase_stats.get("evaluator_calls", 0)) + 1
            evaluation_cache[key] = (
                float(fitness_value),
                _validate_descriptor(descriptor_value),
            )
        else:
            phase_stats["cache_hits"] = int(phase_stats.get("cache_hits", 0)) + 1
        return evaluation_cache[key]

    while generation < generations:
        generation_started = time.perf_counter()
        phase_stats = {
            "evaluation_seconds": 0.0,
            "evaluator_calls": 0,
            "cache_hits": 0,
            "novelty_seconds": 0.0,
            "archive_seconds": 0.0,
            "history_seconds": 0.0,
            "reproduction_seconds": 0.0,
            "migration_seconds": 0.0,
        }
        evaluated_islands: list[list[dict[str, object]]] = []
        island_novelty: list[np.ndarray] = []
        generation_best = -float("inf")
        generation_best_genome: Genome | None = None

        for island_index, population in enumerate(islands):
            evaluated = [cached_evaluation(genome) for genome in population]
            fitness = np.asarray([float(row[0]) for row in evaluated], dtype=float)
            descriptors = [_validate_descriptor(row[1]) for row in evaluated]
            if not np.isfinite(fitness).all():
                raise ValueError("Evaluator returned non-finite fitness")
            if any(
                len(descriptor["rates"]) != len(descriptors[0]["rates"])
                for descriptor in descriptors
            ):
                raise ValueError("Evaluator returned inconsistent behaviour descriptors")

            novelty_started = time.perf_counter()
            novelty = _novelty_scores(descriptors, archives[island_index])
            phase_stats["novelty_seconds"] = float(phase_stats["novelty_seconds"]) + (
                time.perf_counter() - novelty_started
            )
            combined = (
                (1.0 - config.novelty_weight) * _rank(fitness)
                + config.novelty_weight * _rank(novelty)
            )
            rows = [
                {
                    "genome": _json_copy(genome),
                    "fitness": float(fitness[index]),
                    "descriptor": descriptors[index],
                    "novelty": float(novelty[index]),
                    "selection_score": float(combined[index]),
                }
                for index, genome in enumerate(population)
            ]
            if lineage is not None:
                for row, individual in zip(rows, lineage.ids[island_index]):
                    row["individual_id"] = individual
            evaluated_islands.append(rows)
            island_novelty.append(novelty)
            best_index = int(np.argmax(fitness))
            if fitness[best_index] > generation_best:
                generation_best = float(fitness[best_index])
                generation_best_genome = _json_copy(population[best_index])

            archive_started = time.perf_counter()
            archived_behaviours = {
                str(item["behaviour_fingerprint"]) for item in archives[island_index]
            }
            for index in np.argsort(novelty)[::-1]:
                descriptor = descriptors[int(index)]
                behaviour_id = str(descriptor["behaviour_fingerprint"])
                if novelty[int(index)] > 0 and behaviour_id not in archived_behaviours:
                    archives[island_index].append(descriptor)
                    archived_behaviours.add(behaviour_id)
            archives[island_index] = archives[island_index][-config.archive_capacity:]
            phase_stats["archive_seconds"] = float(phase_stats["archive_seconds"]) + (
                time.perf_counter() - archive_started
            )

        history_started = time.perf_counter()
        generation += 1
        genome_fingerprints = [
            _fingerprint(row["genome"])
            for rows in evaluated_islands for row in rows
        ]
        behaviour_fingerprints = [
            str(row["descriptor"]["behaviour_fingerprint"])
            for rows in evaluated_islands for row in rows
        ]
        signal_fingerprints = [
            str(row["descriptor"]["signal_fingerprint"])
            for rows in evaluated_islands for row in rows
        ]
        island_family_counts: list[dict[str, int]] = []
        family_counts: dict[str, int] = {}
        island_class_counts: list[dict[str, int]] = []
        class_counts: dict[str, int] = {}
        island_other_structures: list[dict[str, object]] = []
        island_population_motifs: list[dict[str, object]] = []
        for rows in evaluated_islands:
            island_counts: dict[str, int] = {}
            island_classes: dict[str, int] = {}
            for row in rows:
                families = set(row["descriptor"]["families"])
                # Family labels are intentionally multi-label for hybrids.
                for family in families:
                    island_counts[family] = island_counts.get(family, 0) + 1
                strategy_class = _strategy_family_class(families)
                island_classes[strategy_class] = island_classes.get(strategy_class, 0) + 1
            island_other_structures.append(_summarize_other_structures(rows))
            island_population_motifs.append(_summarize_population_motifs(rows))
            island_family_counts.append(island_counts)
            island_class_counts.append(island_classes)
            for family, count in island_counts.items():
                family_counts[family] = family_counts.get(family, 0) + count
            for strategy_class, count in island_classes.items():
                class_counts[strategy_class] = class_counts.get(strategy_class, 0) + count
        all_rows = [row for rows in evaluated_islands for row in rows]
        other_structures = _summarize_other_structures(all_rows, limit=12)
        population_motifs = _summarize_population_motifs(all_rows)
        history.append({
            "generation": generation,
            "unclassified_structure_diagnostics": other_structures,
            "island_unclassified_structure_diagnostics": island_other_structures,
            "population_motif_diagnostics": population_motifs,
            "island_population_motif_diagnostics": island_population_motifs,
            "best_fitness": generation_best,
            "best_genome_fingerprint": _fingerprint(generation_best_genome or {}),
            "mean_novelty": float(np.mean([
                score for scores in island_novelty for score in scores
            ])),
            "island_best_fitness": [
                max(float(row["fitness"]) for row in rows)
                for rows in evaluated_islands
            ],
            "unique_genomes": len(set(genome_fingerprints)),
            "unique_behaviours": len(set(behaviour_fingerprints)),
            "unique_signal_streams": len(set(signal_fingerprints)),
            "island_unique_signal_streams": [
                len({str(row["descriptor"]["signal_fingerprint"]) for row in rows})
                for rows in evaluated_islands
            ],
            "island_unique_genomes": [
                len({_fingerprint(row["genome"]) for row in rows})
                for rows in evaluated_islands
            ],
            "island_unique_behaviours": [
                len({str(row["descriptor"]["behaviour_fingerprint"]) for row in rows})
                for rows in evaluated_islands
            ],
            # Multi-label counts can exceed population size when hybrids carry
            # their component-family labels. Exclusive class counts sum exactly
            # to the population and are suitable for composition comparisons.
            "strategy_family_population_counts": family_counts,
            "island_strategy_family_population_counts": island_family_counts,
            "strategy_family_class_population_counts": class_counts,
            "island_strategy_family_class_population_counts": island_class_counts,
        })
        phase_stats["history_seconds"] = float(phase_stats["history_seconds"]) + (
            time.perf_counter() - history_started
        )

        # Prepare the next population even at the stopping generation so resume
        # follows the same deterministic RNG trajectory as an uninterrupted run.
        reproduction_started = time.perf_counter()
        next_islands: list[list[Genome]] = []
        protected_elite_counts: list[int] = []
        niche_retention: list[dict[str, object]] = []
        transition = lineage.start(generation) if lineage is not None else None
        for island_index, (rows, rng) in enumerate(zip(evaluated_islands, rngs)):
            ranked = sorted(
                rows, key=lambda row: float(row["selection_score"]), reverse=True
            )
            elites = sorted(
                rows, key=lambda row: float(row["fitness"]), reverse=True
            )
            next_population: list[Genome] = []
            next_behaviours: set[str] = set()
            family_elite_counts: dict[str, int] = {}

            def retain_elite(row: dict[str, object]) -> None:
                behaviour = str(row["descriptor"]["behaviour_fingerprint"])
                if behaviour in next_behaviours:
                    return
                next_population.append(_json_copy(row["genome"]))
                if transition is not None:
                    transition.retain(island_index, row["individual_id"])
                next_behaviours.add(behaviour)
                families = set(row["descriptor"]["families"])
                # A multi-family genome is explicitly hybrid and cannot
                # satisfy a protected quota for any component family.
                if "hybrid" not in families:
                    for family in families:
                        if family not in {"hybrid_or_other", "other", "random_fallback"}:
                            family_elite_counts[family] = family_elite_counts.get(family, 0) + 1

            # Preserve the strongest overall behaviours first.
            for row in elites:
                retain_elite(row)
                if len(next_population) >= config.elite_count:
                    break

            # Preserve a floor for every recognizable family, then allocate
            # a small number of extra family slots using training-only fitness
            # and novelty (the same combined selection score used by evolution).
            if config.minimum_family_elites:
                families = sorted({
                    family
                    for row in rows
                    if "hybrid" not in row["descriptor"]["families"]
                    for family in row["descriptor"]["families"]
                    if family not in {"hybrid_or_other", "other", "random_fallback"}
                })
                family_quotas = {
                    family: config.minimum_family_elites for family in families
                }
                family_scores = {}
                for family in families:
                    family_rows = sorted(
                        (
                            row for row in rows
                            if (
                                "hybrid" not in row["descriptor"]["families"]
                                and family in row["descriptor"]["families"]
                            )
                        ),
                        key=lambda row: float(row["selection_score"]),
                        reverse=True,
                    )
                    top_rows = family_rows[:min(3, len(family_rows))]
                    family_scores[family] = float(np.mean([
                        float(row["selection_score"]) for row in top_rows
                    ]))

                # Give one additional protected slot to the strongest half of
                # the available families. This is deliberately capped so that
                # family protection cannot consume the whole population.
                bonus_count = min(len(families), len(families) // 2)
                bonus_families = sorted(
                    families,
                    key=lambda family: (-family_scores[family], family),
                )[:bonus_count]
                for family in bonus_families:
                    family_quotas[family] += 1

                for family in families:
                    for row in elites:
                        if family_elite_counts.get(family, 0) >= family_quotas[family]:
                            break
                        if family in row["descriptor"]["families"]:
                            retain_elite(row)
                        if len(next_population) >= config.population_per_island:
                            break
                    if len(next_population) >= config.population_per_island:
                        break

            # Habitat resources are limited. Protect only qualified specialists
            # that win a local competition; leave room for births.
            # Scarce habitats choose first, then conservative worst-era return.
            if config.niche_elite_slots:
                eligible = [row for row in elites if float(row["fitness"]) > 0
                            and row["descriptor"].get("niche_scores")]
                represented = {
                    niche for row in eligible
                    if row["descriptor"]["behaviour_fingerprint"] in next_behaviours
                    for niche in row["descriptor"]["niche_scores"]
                }
                niches = sorted({niche for row in eligible
                                 for niche in row["descriptor"]["niche_scores"]})
                retained = []
                limit = min(config.niche_elite_slots, max(
                    0, config.population_per_island * 3 // 4 - len(next_population)
                ))
                counts = {n: len({row["descriptor"]["behaviour_fingerprint"]
                                  for row in eligible if n in row["descriptor"]["niche_scores"]})
                          for n in niches}
                for niche in sorted(niches, key=lambda n: (counts[n], n)):
                    if len(retained) >= limit:
                        break
                    contenders = [row for row in eligible
                                  if niche in row["descriptor"]["niche_scores"]]
                    if not contenders:
                        continue
                    best = max(contenders, key=lambda row: (
                        row["descriptor"]["niche_scores"][niche], row["fitness"]
                    ))
                    # Existing generalists qualify as habitat champions only if
                    # they actually win that niche's local competition.
                    if best["descriptor"]["behaviour_fingerprint"] in next_behaviours:
                        continue
                    retain_elite(best)
                    represented.update(best["descriptor"]["niche_scores"])
                    retained.append({"niche": niche, "score": best["descriptor"]["niche_scores"][niche],
                                     "genome": _fingerprint(best["genome"])})
                previous = (history[-2].get("island_niche_resources", [])
                            if len(history) > 1 else [])
                prior_index = len(niche_retention)
                previously_occupied = set(previous[prior_index]["eligible_counts"]) if previous else set()
                niche_retention.append({
                    "eligible_counts": counts,
                    "lost_qualified_niches": sorted(previously_occupied - set(niches)),
                    "new_qualified_niches": sorted(set(niches) - previously_occupied),
                    "represented_niches": sorted(represented),
                    "additional_retained": retained,
                })
            protected_elite_counts.append(len(next_population))

            def select_parent() -> dict[str, object]:
                count = min(config.tournament_size, len(ranked))
                indices = rng.choice(len(ranked), size=count, replace=False)
                winner = max(
                    (ranked[int(index)] for index in indices),
                    key=lambda row: float(row["selection_score"]),
                )
                return winner

            while len(next_population) < config.population_per_island:
                child: Genome | None = None
                child_behaviour = ""
                for _attempt in range(12):
                    first, second = select_parent(), select_parent()
                    proposed = reproduce(_json_copy(first["genome"]), _json_copy(second["genome"]), rng)
                    # Generic callbacks expose tournament winners only. Do not infer an operator.
                    parent_slots = (0, 1)
                    operation = "unknown_selected_parents"
                    if isinstance(proposed, Reproduction):
                        parent_slots, operation = proposed.parent_slots, proposed.operation
                        proposed = proposed.genome
                    if not isinstance(proposed, dict):
                        raise ValueError("reproduce must return a genome dictionary")
                    proposed = _json_copy(proposed)
                    _, descriptor = cached_evaluation(proposed)
                    proposed_behaviour = str(descriptor["behaviour_fingerprint"])
                    child = proposed
                    child_behaviour = proposed_behaviour
                    if proposed_behaviour not in next_behaviours:
                        break
                if child is None:
                    raise RuntimeError("Reproduction failed to produce a child")
                if transition is not None:
                    parents = (first["individual_id"], second["individual_id"])
                    selected = [parents[i] for i in parent_slots]
                    fingerprint = _fingerprint(child)
                    matches = sorted({parents[i] for i in parent_slots
                                      if _fingerprint((first, second)[i]["genome"]) == fingerprint})
                    transition.birth(island_index, selected, operation, fingerprint,
                                     _attempt + 1, matches)
                next_population.append(child)
                next_behaviours.add(child_behaviour)
            next_islands.append(next_population)
        if config.niche_elite_slots:
            history[-1]["island_niche_resources"] = niche_retention
        phase_stats["reproduction_seconds"] = float(phase_stats["reproduction_seconds"]) + (
            time.perf_counter() - reproduction_started
        )

        if generation % config.migration_interval == 0:
            migration_started = time.perf_counter()
            migrants = [
                _select_diverse_rows(rows, config.migrants_per_island)
                for rows in evaluated_islands
            ]
            for target_index, target_population in enumerate(next_islands):
                incoming = migrants[(target_index - 1) % config.islands]
                existing_behaviours = {
                    str(cached_evaluation(genome)[1]["behaviour_fingerprint"])
                    for genome in target_population
                }
                replaceable = list(range(
                    len(target_population) - 1,
                    protected_elite_counts[target_index] - 1,
                    -1,
                ))
                for source_row in incoming:
                    migrant = _json_copy(source_row["genome"])
                    if not replaceable:
                        break
                    migrant_descriptor = cached_evaluation(migrant)[1]
                    migrant_behaviour = str(migrant_descriptor["behaviour_fingerprint"])
                    if migrant_behaviour in existing_behaviours:
                        continue
                    replace_index = replaceable.pop(0)
                    removed_behaviour = str(
                        cached_evaluation(target_population[replace_index])[1]["behaviour_fingerprint"]
                    )
                    existing_behaviours.discard(removed_behaviour)
                    target_population[replace_index] = migrant
                    if transition is not None:
                        transition.migrate((target_index - 1) % config.islands, target_index,
                                           replace_index, source_row["individual_id"], _fingerprint(migrant))
                    existing_behaviours.add(migrant_behaviour)
            phase_stats["migration_seconds"] = float(phase_stats["migration_seconds"]) + (
                time.perf_counter() - migration_started
            )
        if transition is not None:
            history[-1]["lineage"] = transition.finish()
            history[-1]["lineage"]["evaluated_fingerprints"] = [
                [_fingerprint(row["genome"]) for row in rows] for rows in evaluated_islands
            ]
        islands = next_islands

        checkpoint_started = time.perf_counter()
        save_training_checkpoint(
            checkpoint,
            run_signature=run_signature,
            generation=generation,
            population=islands,
            rng_state={
                "runtime": "island_evolution_v4",
                "config": expected_config,
                "archives": archives,
                "island_rng_states": [rng.bit_generator.state for rng in rngs],
                **({"lineage": lineage.state()} if lineage is not None else {}),
            },
            history=history,
        )
        checkpoint_seconds = time.perf_counter() - checkpoint_started
        generation_seconds = time.perf_counter() - generation_started
        evaluation_seconds = float(phase_stats["evaluation_seconds"])
        runtime_metrics.append({
            "generation": generation,
            "generation_wall_seconds": generation_seconds,
            "evaluation_seconds": evaluation_seconds,
            "checkpoint_seconds": checkpoint_seconds,
            "other_seconds": max(0.0, generation_seconds - evaluation_seconds - checkpoint_seconds),
            "evaluator_calls": int(phase_stats["evaluator_calls"]),
            "evaluation_cache_hits": int(phase_stats["cache_hits"]),
            "novelty_seconds": float(phase_stats["novelty_seconds"]),
            "archive_seconds": float(phase_stats["archive_seconds"]),
            "history_seconds": float(phase_stats["history_seconds"]),
            "reproduction_seconds": float(phase_stats["reproduction_seconds"]),
            "migration_seconds": float(phase_stats["migration_seconds"]),
        })
        # Keep only the next generation's cache entries. Candidate descriptors
        # contain trade events, so retaining every attempted child would grow
        # memory with the total number of generations.
        evaluation_cache = {
            _fingerprint(genome): evaluation_cache[_fingerprint(genome)]
            for population in islands
            for genome in population
            if _fingerprint(genome) in evaluation_cache
        }

    # Every genome in the final population has already been evaluated while
    # preparing that population. Reuse the generation cache instead of
    # repeating the full fitness and behaviour workload here.
    final_rows = [
        (float(cached_evaluation(genome)[0]), genome)
        for population in islands for genome in population
    ]
    best_fitness, best_genome = max(final_rows, key=lambda row: row[0])
    return IslandEvolutionResult(
        generation=generation,
        islands=islands,
        history=history,
        best_genome=_json_copy(best_genome),
        best_fitness=float(best_fitness),
        runtime_metrics=runtime_metrics,
    )
