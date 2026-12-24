from dataclasses import replace

import pytest

from edge.island_evolution import IslandEvolutionConfig, run_island_evolution
from edge.lineage import Lineage, Reproduction
from edge.training_checkpoint import load_training_checkpoint


def evaluate(genome):
    x = genome["x"]
    return float(x % 101), {"rates": [x / 1000], "trades": [str(x)],
                           "signal_fingerprint": str(x), "behaviour_fingerprint": str(x),
                           "families": [], "niche_scores": {"habitat": 1.0}}


def reproduce(first, second, rng):
    if rng.random() < 0.5:
        return Reproduction({"x": int(first["x"] + rng.integers(1, 500))},
                            "mutation", (0,))
    return Reproduction({"x": int((first["x"] + second["x"]) // 2 + rng.integers(1, 500))},
                        "crossover", (0, 1))


def test_lineage_observational_and_resume_exact(tmp_path):
    base = IslandEvolutionConfig(islands=3, population_per_island=8,
                                 elite_count=1, tournament_size=2,
                                 migration_interval=1, migrants_per_island=2,
                                 niche_elite_slots=2)
    initial = [[{"x": i * 100 + j} for j in range(8)] for i in range(3)]

    def run(name, generations, enabled, resume=False):
        return run_island_evolution(
            None if resume else initial, evaluate=evaluate, reproduce=reproduce,
            seed=91, generations=generations,
            config=replace(base, lineage_telemetry=enabled),
            checkpoint_path=tmp_path / name, run_signature=name, resume=resume,
        )
    plain = run("plain", 6, False)
    traced = run("traced", 6, True)
    run("resume", 2, True)
    resumed = run("resume", 6, True, True)
    assert traced.islands == plain.islands == resumed.islands
    assert traced.best_genome == plain.best_genome == resumed.best_genome
    assert traced.best_fitness == plain.best_fitness == resumed.best_fitness
    assert [{k: v for k, v in row.items() if k != "lineage"}
            for row in traced.history] == plain.history
    assert traced.history == resumed.history
    states = {name: load_training_checkpoint(tmp_path / name, expected_run_signature=name)["rng_state"]
              for name in ["plain", "traced", "resume"]}
    for key in ["archives", "island_rng_states"]:
        assert states["plain"][key] == states["traced"][key] == states["resume"][key]
    assert states["traced"]["lineage"] == states["resume"]["lineage"]
    assert "lineage" not in states["plain"]
    previous = {f"f:{i}:{j}" for i in range(3) for j in range(8)}
    ancestry = {x: {x} for x in previous}
    observed = set()
    extinct = set()
    for row in traced.history:
        log = row["lineage"]
        current = {x for island in log["evaluated_ids"] for x in island}
        assert current == previous
        next_ids = [x for island in log["next_ids"] for x in island]
        after = set(next_ids)
        assert len(after) == len(next_ids) == 24
        for event in log["events"]:
            assert event["id"] not in ancestry
            assert set(event["parents"]) <= current
            op = event["operation"]
            observed.add(op)
            assert len(event["parents"]) == (2 if op == "crossover" else 1)
            if op == "migration_copy":
                assert event["replaced"] not in after
                assert event["source_island"] != event["island"]
            else:
                assert 1 <= event["accepted_attempt"] <= 12
            ancestry[event["id"]] = set().union(*(ancestry[p] for p in event["parents"]))
        assert set(log["retired_individual_ids"]) == current - after
        assert set(log["discarded_new_ids"]) == {e["id"] for e in log["events"]} - after
        assert log["retained_individuals"] == len(current & after)
        before_founders = set().union(*(ancestry[p] for p in current))
        after_founders = set().union(*(ancestry[p] for p in after))
        assert set(log["extinct_founder_ids"]) == before_founders - after_founders
        extinct.update(log["extinct_founder_ids"])
        assert not extinct & after_founders
        assert log["surviving_founders"] == len(after_founders)
        previous = after
    assert observed == {"mutation", "crossover", "migration_copy"}
    assert states["traced"]["lineage"]["ancestry"] == {x: sorted(ancestry[x]) for x in previous}
    with pytest.raises(ValueError, match="configuration"):
        run("traced", 7, False, True)


def test_identical_genomes_have_separate_ids_and_unknown_operator(tmp_path):
    config = IslandEvolutionConfig(islands=2, population_per_island=4,
                                   elite_count=1, lineage_telemetry=True)
    result = run_island_evolution(
        [[{"x": 1}] * 4 for _ in range(2)], evaluate=evaluate,
        reproduce=lambda first, second, rng: first, config=config,
        seed=12, generations=1, checkpoint_path=tmp_path / "duplicate",
        run_signature="duplicate")
    log = result.history[0]["lineage"]
    assert len(set(sum(log["evaluated_ids"], []))) == 8
    assert len(set(sum(log["next_ids"], []))) == 8
    assert all(event["operation"] == "unknown_selected_parents"
               and event["accepted_attempt"] == 12
               and set(event["identical_genome_parent_ids"]) == set(event["parents"])
               for event in log["events"])


def test_invalid_lineage_checkpoint_rejected():
    state = Lineage.founders(2, 4).state()
    state["ids"][0][0] = state["ids"][0][1]
    with pytest.raises(ValueError, match="Invalid lineage"):
        Lineage.restore(state, 2, 4)
    with pytest.raises(ValueError, match="receipt"):
        Reproduction({"x": 1}, "mutation", (0, 1))
