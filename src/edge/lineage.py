"""Observational ancestry of island individuals, never an input to selection."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Reproduction:
    """Optional operator receipt: parent slots refer to the two tournament winners.

    This describes the invoked operator, not which individual genes survived it.
    """
    genome: dict[str, object]
    operation: str
    parent_slots: tuple[int, ...]

    def __post_init__(self):
        if (self.operation not in {"mutation", "crossover"}
                or self.parent_slots != ((0,) if self.operation == "mutation" else (0, 1))):
            raise ValueError("Invalid reproduction operator receipt")


class Lineage:
    """Stable per-run IDs; only current ancestry is stored in runtime state."""

    def __init__(self, state):
        self.ids = state["ids"]
        self.ancestry = state["ancestry"]

    @classmethod
    def founders(cls, islands, size):
        ids = [[f"f:{i}:{j}" for j in range(size)] for i in range(islands)]
        return cls({"ids": ids, "ancestry": {x: [x] for row in ids for x in row}})

    @classmethod
    def restore(cls, state, islands, size):
        if not isinstance(state, dict) or set(state) != {"ids", "ancestry"}:
            raise ValueError("Missing or incompatible lineage state")
        obj = cls(state)
        flattened = [x for row in obj.ids for x in row]
        founders = {f"f:{i}:{j}" for i in range(islands) for j in range(size)}
        if (len(obj.ids) != islands or any(len(row) != size for row in obj.ids)
                or len(set(flattened)) != len(flattened)
                or set(flattened) != set(obj.ancestry)
                or any(not a or sorted(set(a)) != a or not set(a) <= founders
                       for a in obj.ancestry.values())):
            raise ValueError("Invalid lineage checkpoint")
        return obj

    def state(self):
        return {"ids": self.ids, "ancestry": self.ancestry}

    def start(self, generation):
        return Transition(self, generation)


class Transition:
    def __init__(self, lineage, generation):
        self.lineage = lineage
        self.generation = generation
        self.ids = [[] for _ in lineage.ids]
        self.parents = dict(lineage.ancestry)
        self.events = []

    def retain(self, island, individual):
        self.ids[island].append(individual)

    def birth(self, island, parents, operation, fingerprint, attempt, matches):
        individual = f"b:{self.generation}:{island}:{len(self.ids[island])}"
        self.parents[individual] = sorted({f for p in parents for f in self.parents[p]})
        self.ids[island].append(individual)
        self.events.append({"id": individual, "operation": operation,
                            "parents": list(parents), "island": island,
                            "fingerprint": fingerprint, "accepted_attempt": attempt,
                            "identical_genome_parent_ids": matches})

    def migrate(self, source, target, slot, parent, fingerprint):
        individual = f"m:{self.generation}:{target}:{slot}"
        removed = self.ids[target][slot]
        self.parents[individual] = list(self.parents[parent])
        self.ids[target][slot] = individual
        self.events.append({"id": individual, "operation": "migration_copy",
                            "parents": [parent], "source_island": source,
                            "island": target, "replaced": removed,
                            "fingerprint": fingerprint})

    def finish(self):
        before = {x for row in self.lineage.ids for x in row}
        after = {x for row in self.ids for x in row}
        old_founders = {f for x in before for f in self.parents[x]}
        new_founders = {f for x in after for f in self.parents[x]}
        summaries = []
        for row in self.ids:
            counts = Counter(f for x in row for f in self.parents[x])
            summaries.append({"founder_count": len(counts),
                              "founder_descendant_counts": dict(sorted(counts.items())),
                              "founder_island_count": len({f.split(":")[1] for f in counts}),
                              "distinct_ancestry_sets": len({tuple(self.parents[x]) for x in row})})
        result = {
            "evaluated_ids": self.lineage.ids,
            "next_ids": self.ids,
            "events": self.events,
            "retained_individuals": len(before & after),
            "retired_individual_ids": sorted(before - after),
            "discarded_new_ids": sorted({e["id"] for e in self.events} - after),
            "surviving_founders": len(new_founders),
            "extinct_founder_ids": sorted(old_founders - new_founders),
            "islands": summaries,
        }
        self.lineage.ids = self.ids
        self.lineage.ancestry = {x: self.parents[x] for x in sorted(after)}
        return result
