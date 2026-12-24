import numpy as np
import pandas as pd
import pytest

from edge.niche_selection import TrainingNiches, NICHE_AXES
from edge.island_evolution import IslandEvolutionConfig, run_island_evolution
from edge.island_program_research import run_island_program_research
from edge.config import ExecutionConfig, RiskConfig
from test_island_program_research import _market_frame


def fake_niches():
    n = TrainingNiches.__new__(TrainingNiches)
    n.index = pd.date_range("2024-01-01", periods=180, freq="h", tz="UTC")
    n.calibration_end, n.era2_end = 60, 120
    n.labels = np.full((180, 3), "other", dtype=object)
    n.valid = np.ones(180, dtype=bool)
    return n


def test_niches_use_completed_signal_bar_and_require_persistence():
    n = fake_niches()
    positions = np.r_[np.arange(61, 101, 2), np.arange(121, 161, 2)]
    n.labels[positions, 0] = "range"
    n.labels[positions + 1, 0] = "trend_up"
    t = pd.DataFrame({"entry_time": n.index[positions + 1], "exit_time": n.index[positions + 1], "net_r": 1.0})
    scores = n.scores(t)
    assert scores[f"{NICHE_AXES[0]}:range"] == pytest.approx(0.5)
    assert f"{NICHE_AXES[0]}:trend_up" not in scores
    # One lucky era or nine observations in an era cannot win resource.
    t.loc[20:, "net_r"] = -1.0
    assert n.scores(t) == {}
    assert n.scores(t.iloc[np.r_[0:9, 20:40]]) == {}


def test_calibration_and_cross_era_trade_excluded():
    n = fake_niches()
    n.labels[:, 0] = "range"
    pos = np.r_[np.arange(0, 20), np.arange(100, 109), np.arange(130, 150)]
    t = pd.DataFrame({"entry_time": n.index[pos + 1], "exit_time": n.index[pos+1], "net_r": 1.0})
    # Calibration 20 + only nine in second era: insufficient.
    assert n.scores(t) == {}
    t.loc[len(t)] = [n.index[119], n.index[120], 100.]
    assert n.scores(t) == {}


def test_habitat_model_is_fitted_on_calibration_prefix():
    from edge.island_program_research import _prepare_frames
    train, *_ = _prepare_frames(_market_frame(1200), timeframe="M15", source_timeframe="M15")
    a = TrainingNiches(train)
    changed = train.copy()
    changed.iloc[a.calibration_end:, changed.columns.get_loc("close")] *= 2
    b = TrainingNiches(changed)
    assert a.model == b.model
    np.testing.assert_array_equal(a.labels[:a.calibration_end], b.labels[:a.calibration_end])


def test_niche_resource_retains_only_eligible_unrepresented_and_resume(tmp_path):
    cfg = IslandEvolutionConfig(islands=2, population_per_island=8, elite_count=1,
                                minimum_family_elites=0, niche_elite_slots=2,
                                migration_interval=1)
    pops = [[{"id": 10*i+j} for j in range(8)] for i in range(2)]

    def evaluate(g):
        i = g["id"] % 10
        # Global elite 7 covers A; 6 covers A and B; globally ineligible 0 covers C.
        niches = {7: {"A": 1.0}, 6: {"A": .9, "B": .6}, 5: {"B": .5}, 0: {"C": 9.0}}.get(i, {})
        return float(i-1), {"rates":[i/10], "trades":[], "signal_fingerprint":str(g["id"]),
                            "behaviour_fingerprint":str(g["id"]), "families":["other"],
                            "niche_scores":niches}

    def reproduce(a, b, rng):
        return {"id": int(rng.integers(1, 10000))}
    kwargs = dict(evaluate=evaluate, reproduce=reproduce, config=cfg, seed=2, run_signature="niche-v1")
    first = run_island_evolution(pops, **kwargs, generations=1, checkpoint_path=tmp_path/"r.json")
    for i, row in enumerate(first.history[0]["island_niche_resources"]):
        assert row["eligible_counts"] == {"A": 2, "B": 2}
        assert row["represented_niches"] == ["A","B"]
        assert row["additional_retained"][0]["niche"] == "B"
        assert len(row["additional_retained"]) == 1
        assert {"id": 10*i+6} in first.islands[i]
    resumed = run_island_evolution(None, **kwargs, generations=2, checkpoint_path=tmp_path/"r.json", resume=True)
    full = run_island_evolution(pops, **kwargs, generations=2, checkpoint_path=tmp_path/"f.json")
    assert resumed.islands == full.islands
    assert resumed.history == full.history


def test_niche_research_entrypoint_and_checkpoint_configuration(tmp_path):
    cfg = IslandEvolutionConfig(islands=2, population_per_island=4, elite_count=1,
                                minimum_family_elites=0, niche_elite_slots=1)
    kw = dict(raw_frame=_market_frame(1200), timeframe="M15", source_timeframe="M15",
              symbol="EURUSD", execution=ExecutionConfig(), risk=RiskConfig(), pip_size=0.0001,
              price_basis="mid", generations=1, seed=12, min_train_trades=1, min_validation_trades=1,
              checkpoint_path=tmp_path/"checkpoint.json", output_dir=tmp_path/"report")
    report = run_island_program_research(**kw, config=cfg)
    assert report["runtime"]["niche_elite_slots"] == 1
    assert report["runtime"]["niche_habitat_model"]["fit_rows"] <= 240
    assert len(report["runtime"]["history"][0]["island_niche_resources"]) == 2
    assert report["final_test"] is None
    with pytest.raises(ValueError, match="run signature"):
        run_island_program_research(**kw, config=IslandEvolutionConfig(islands=2,
            population_per_island=4, elite_count=1, minimum_family_elites=0), resume=True)
