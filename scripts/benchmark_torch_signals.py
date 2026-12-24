"""Measure signal evaluation and verify exact parity on training data only."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from edge.data import validate_source_interval
from edge.island_program_research import _prepare_frames
from edge.program import evaluate_program
from edge.program_evolution import available_strategy_families, strategy_family_program
from edge.providers import CSVOHLCProvider
from edge.torch_signals import TorchSignalEvaluator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--symbol", default="EURUSD")
    p.add_argument("--source-timeframe", default="M1")
    p.add_argument("--timeframe", default="H4")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--programs", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--output", default="results/torch-signal-profile.json")
    args = p.parse_args()
    if not 1 <= args.programs <= 2000:
        p.error("--programs must be between 1 and 2000")
    raw = CSVOHLCProvider(args.input).load(args.symbol, args.source_timeframe)
    validate_source_interval(raw, args.source_timeframe)
    training, _, _, features = _prepare_frames(raw, timeframe=args.timeframe, source_timeframe=args.source_timeframe)
    rng = np.random.default_rng(args.seed)
    families = available_strategy_families(features)
    programs = [strategy_family_program(families[i % len(families)], features, rng) for i in range(args.programs)]
    start = time.perf_counter()
    evaluator = TorchSignalEvaluator(training, args.device, verify=False)
    evaluator(programs[0])  # Include one-time tensor transfer and initialization separately.
    setup = time.perf_counter() - start
    evaluate_program(programs[0], training)
    cpu_seconds = tensor_seconds = 0.0
    mismatches = []
    for program in programs:
        start = time.perf_counter()
        reference = evaluate_program(program, training)
        cpu_seconds += time.perf_counter() - start
        start = time.perf_counter()
        candidate = evaluator(program)
        tensor_seconds += time.perf_counter() - start
        if not candidate.equals(reference):
            mismatches.append({"fingerprint": program.fingerprint(), "bars": int((candidate != reference).sum())})
    report = {"device": args.device, "torch_version": evaluator.torch.__version__,
              "train_bars": len(training), "programs": len(programs), "seed": args.seed,
              "setup_seconds": setup, "cpu_signal_seconds": cpu_seconds,
              "tensor_signal_seconds": tensor_seconds,
              "signal_only_speedup": cpu_seconds / tensor_seconds if tensor_seconds else None,
              "rolling_reference_calls": evaluator.rolling_reference_calls,
              "exact_signal_parity": not mismatches, "mismatches": mismatches,
              "execution_backend": "not evaluated", "validation_evaluated": False, "final_test_evaluated": False,
              "warning": "Timing is signal evaluation only, not full strategy or backtest speedup."}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
