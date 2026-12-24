import numpy as np
import pandas as pd
import pytest

from edge.config import ExecutionConfig, RiskConfig
from edge.island_evolution import IslandEvolutionConfig
from edge.island_program_research import run_island_program_research
from edge.program import Expr, StrategyProgram, evaluate_program
from edge.program_evolution import random_expression
from edge.torch_signals import TorchSignalEvaluator


torch = pytest.importorskip("torch")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def f(name): return Expr("feature", value=name)
def c(value): return Expr("const", value=value)
def b(op, left, right): return Expr(op, (left, right))
def u(op, expr, value=None): return Expr(op, (expr,), value=value)


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_signal_nulls_operations_and_causality(device):
    data = pd.DataFrame({"ratio_a": [0., 1., 2., np.nan, -1., 4., np.inf, 0., 2.],
                         "ratio_b": [1., 2., 0., 1., 0., -2., 3., np.nan, -1.]},
                        index=pd.date_range("2024-01-01", periods=9, tz="UTC"))
    a, d = f("ratio_a"), f("ratio_b")
    truth = b("gt", a, c(0))
    falsehood = b("lt", d, c(0))
    roots = [b("gt", b(op, a, c(1)), d) for op in ("add", "sub", "mul", "div", "min", "max")]
    roots += [b("gt", u(op, a, val), d) for op, val in (("abs", None), ("lag", 2), ("rolling_mean", 3), ("rolling_std", 3))]
    roots += [b("cross_above", a, d), b("cross_below", a, d), b("and", truth, falsehood), b("or", truth, falsehood), u("not", truth)]
    roots += [b("gt", b("div", a, d), c(0))]
    evaluator = TorchSignalEvaluator(data, device, verify=True)
    prefix = TorchSignalEvaluator(data.iloc[:6], device, verify=True)
    for root in roots:
        program = StrategyProgram(root, u("not", root))
        expected = evaluate_program(program, data)
        pd.testing.assert_series_equal(evaluator(program), expected)
        pd.testing.assert_series_equal(prefix(program), expected.iloc[:6])


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_random_programs_match_reference(device):
    rng = np.random.default_rng(441)
    features = ("ema_12", "ema_26", "atr_14", "rsi_14", "ema_gap_atr", "range_atr", "close")
    frame = pd.DataFrame({column: rng.normal(0.5, 1.0, 600) for column in features},
                         index=pd.date_range("2025-01-01", periods=600, freq="h", tz="UTC"))
    frame.iloc[::31, 0] = np.nan
    evaluator = TorchSignalEvaluator(frame, device, verify=True)
    for _ in range(100):
        program = StrategyProgram(random_expression("bool", features, rng), random_expression("bool", features, rng))
        pd.testing.assert_series_equal(evaluator(program), evaluate_program(program, frame))
    assert evaluator.programs_evaluated == 100


def test_cuda_request_never_silently_falls_back():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA requested but unavailable"):
            TorchSignalEvaluator(pd.DataFrame(), "cuda")


@pytest.mark.parametrize("device", DEVICES)
def test_island_tensor_research_parity_and_checkpoint_boundary(tmp_path, device):
    rng = np.random.default_rng(13)
    close = 1.10 + rng.normal(0., 0.00015, 750).cumsum()
    open_ = np.r_[close[0], close[:-1]]
    frame = pd.DataFrame({"open":open_, "high":np.maximum(open_, close)+0.0001,
                          "low":np.minimum(open_, close)-0.0001, "close":close},
                         index=pd.date_range("2024-01-01", periods=750, freq="15min", tz="UTC"))
    kwargs = dict(raw_frame=frame, timeframe="M15", source_timeframe="M15", symbol="EURUSD",
                  execution=ExecutionConfig(), risk=RiskConfig(), pip_size=0.0001, price_basis="mid",
                  seed=17, min_train_trades=1, min_validation_trades=1, generations=2,
                  config=IslandEvolutionConfig(islands=2, population_per_island=4, elite_count=1, tournament_size=2))
    cpu = run_island_program_research(**kwargs, checkpoint_path=tmp_path / "cpu.json", output_dir=tmp_path/"cpu")
    gpu = run_island_program_research(**kwargs, signal_backend=f"torch-{device}", checkpoint_path=tmp_path/"torch.json", output_dir=tmp_path/"torch")
    assert gpu["candidates"] == cpu["candidates"]
    assert gpu["winner"] == cpu["winner"]
    assert gpu["final_test"] is cpu["final_test"] is None
    assert gpu["runtime"]["execution_backend"] == "cpu-reference"
    assert gpu["runtime"]["tensor_program_evaluations"] > 0
    with pytest.raises(ValueError, match="Final holdout is disabled"):
        run_island_program_research(**kwargs, signal_backend=f"torch-{device}", verify_torch_signals=False, run_final_test=True, checkpoint_path=tmp_path/"bad.json", output_dir=tmp_path/"bad")
    with pytest.raises(ValueError, match="signature"):
        run_island_program_research(**kwargs, signal_backend=f"torch-{device}", checkpoint_path=tmp_path/"cpu.json", output_dir=tmp_path/"cpu", resume=True)
