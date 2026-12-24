"""Preregistered small island model; not a financial backtest."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


PEAKS = np.repeat(np.array([[0,0,0], [0,1,1], [1,0,1], [1,1,0]], dtype=np.int8), 8, axis=1)
SEEDS = range(3101, 3121)
N_ISLANDS, SIZE, GENERATIONS = 4, 16, 40


@dataclass(frozen=True)
class Individual:
    genome: np.ndarray
    identity: str
    levels: tuple[frozenset[str], ...]

    @property
    def ancestry(self):
        return frozenset({self.identity}).union(*self.levels)


def offspring(genome, identity, parents):
    """Recent ancestry up to 3 edges; no additional RNG."""
    levels = [frozenset(p.identity for p in parents)]
    for depth in range(2):
        levels.append(frozenset().union(*(p.levels[depth] if len(p.levels) > depth else frozenset()
                                          for p in parents)))
    return Individual(genome, identity, tuple(levels))


def overlap(a, b):
    x, y = a.ancestry, b.ancestry
    return len(x & y) / len(x | y)


def rank(values):
    # Ties share rank. Stable deterministic order.
    values = np.asarray(values)
    return ((values[:, None] > values).sum(axis=1)
            + .5 * ((values[:, None] == values).sum(axis=1) - 1)) / (len(values) - 1)


def heights(scenario, generation):
    if scenario == "static":
        return np.ones(4)
    if scenario != "shift":
        raise ValueError("unknown scenario")
    return np.array([1., .7, .7, .7] if generation <= 20 else [.7, .7, .7, 1.])


def metrics(population, peak_heights):
    genomes = np.stack([p.genome for p in population])
    distances = np.count_nonzero(genomes[:, None, :] != PEAKS[None, :, :], axis=2)
    fitness = np.max(peak_heights - distances / 24, axis=1)
    return genomes, distances, fitness


def simulate(seed, scenario, penalty):
    rng = np.random.default_rng(seed)
    populations = [[Individual(rng.integers(0, 2, 24, dtype=np.int8), f"f:{i}:{j}", ())
                    for j in range(SIZE)] for i in range(N_ISLANDS)]
    series = []
    overlap_values = []
    unchanged = 0
    crossovers = 0
    for g in range(1, GENERATIONS + 1):
        current = []
        best = []
        peak_occupied = np.zeros(4, dtype=bool)
        maxima = []
        for i, population in enumerate(populations):
            genomes, distances, fitness = metrics(population, heights(scenario, g))
            maxima.append(float(fitness.max()))
            peak_occupied |= (distances <= 4).any(axis=0)
            pairwise = np.count_nonzero(genomes[:, None] != genomes[None, :], axis=2)
            novelty = np.sort(pairwise, axis=1)[:, 1:6].mean(axis=1) / 24
            score = .75 * rank(fitness) + .25 * rank(novelty)
            elite = sorted(range(SIZE), key=lambda j: (-fitness[j], j))[:2]
            best.append(population[elite[0]])
            new = [population[j] for j in elite]
            for j in range(2, SIZE):
                first_slots = rng.choice(SIZE, 3, replace=False)
                second_slots = rng.choice(SIZE, 3, replace=False)
                first = population[max(first_slots, key=lambda s: score[s])]
                second = population[max(second_slots, key=lambda s: score[s] - penalty * overlap(first, population[s]))]
                if rng.random() < .55:
                    mask = rng.integers(0, 2, 24, dtype=np.int8).astype(bool)
                    genome = np.where(mask, first.genome, second.genome)
                    crossovers += 1
                    overlap_values.append(overlap(first, second))
                    parents = (first, second)
                else:
                    genome = first.genome.copy()
                    genome[rng.integers(0, 24)] ^= 1
                    parents = (first,)
                unchanged += int(any(np.array_equal(genome, p.genome) for p in parents))
                new.append(offspring(genome, f"b:{g}:{i}:{j}", parents))
            current.append(new)
        series.append({"generation": g, "occupancy": int(peak_occupied.sum()),
                       "best_fitness": max(maxima)})
        if g % 5 == 0:
            for i in range(N_ISLANDS):
                p = best[(i-1) % N_ISLANDS]
                current[i][-1] = offspring(p.genome.copy(), f"m:{g}:{i}", (p,))
        populations = current
    endpoint = {
        "occupancy": float(np.mean([x["occupancy"] for x in series[20:]])),
        "quality": float(np.mean([x["best_fitness"] for x in series[20:]])),
        "recovery": float(np.mean([x["best_fitness"] for x in series[30:]])),
        "kinship": float(np.mean(overlap_values)),
        "unchanged": unchanged,
        "crossovers": crossovers,
    }
    return {"endpoint": endpoint, "series": series}


def summarize(pairs):
    summary = {}
    for scenario in ("static", "shift"):
        grouped = [p for p in pairs if p["scenario"] == scenario]
        endpoints = {}
        for name in ("occupancy", "quality", "recovery", "kinship", "unchanged", "crossovers"):
            base = np.array([p["baseline"]["endpoint"][name] for p in grouped])
            variant = np.array([p["variant"]["endpoint"][name] for p in grouped])
            diff = variant - base
            endpoints[name] = {"baseline_mean": float(base.mean()), "variant_mean": float(variant.mean()),
                               "mean_delta": float(diff.mean()), "median_delta": float(np.median(diff)),
                               "positive": int((diff > 1e-12).sum()), "zero": int((abs(diff) <= 1e-12).sum()),
                               "negative": int((diff < -1e-12).sum())}
        summary[scenario] = endpoints
    gates = {s: {"occupancy_gain": x["occupancy"]["mean_delta"] >= .25,
                 "paired_occupancy": x["occupancy"]["positive"] > 10,
                 "quality": x["quality"]["mean_delta"] >= -.01,
                 "recovery": x["recovery"]["mean_delta"] >= -.01,
                 "kinship_lower": x["kinship"]["mean_delta"] < 0}
             for s, x in summary.items()}
    return {"endpoints": summary, "gates": gates,
            "advance": all(all(v.values()) for v in gates.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = Path(__file__).resolve().parents[1] / "docs/recent-ancestry-synthetic-protocol.md"
    if args.output.exists():
        raise SystemExit("output already exists; do not overwrite experiment")
    pairs = []
    for scenario in ("static", "shift"):
        for seed in SEEDS:
            pairs.append({"scenario": scenario, "seed": seed,
                          "baseline": simulate(seed, scenario, 0.),
                          "variant": simulate(seed, scenario, .25)})
    result = {"protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "pairs": pairs, **summarize(pairs)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
