# Exact sparse backtest event search (experimental)

The verified CUDA signal evaluator sped up expression evaluation, but
CPU single-position execution dominates measured runtime. This branch
preserves the original CPU scalar resolver, with an opt-in candidate-independent
array search that skips known idle bars and uses vectorized exit predicates.
The original fill precedence, risk state, transaction costs, swap, adverse gap
treatment, and timestamps remain unchanged. It is **not** a GPU execution
kernel, and is disabled by default. No research campaign is modified.

The optional `event_search=True` on `run_backtest` precomputes next nonzero
uncontaminated signal positions only at <=20% signal density. For trades with
a potential holding window of at least 21 candles it finds the first possible
exit, then calls the unchanged scalar resolver at that index. Dense programs
use the reference loop. No decision uses future information before entry.

Verification: 25 differential tests assert exact trade and equity DataFrames
(including randomized signal density, dynamic spreads, actual ask OHLC, swaps,
gap exits, opposite signals, maximum daily risk, long/short and time exits).
Synthetic benchmarking showed the largest improvement for sparse signals
(approximately 1.5x on 4,703 bars, 1.6x on 17,718 bars; naturally hardware- and
workload-dependent); no real-data speed or end-to-end improvement is claimed.

After the active habitat campaign completes, run the optional training-only
benchmark on the user's existing EURUSD data for H1 and H4:

```
python scripts/benchmark_backtest_event_search.py --input <EURUSD_M1.csv> --timeframe H1 --programs 30 --repeats 3 --output <new bench.json>
```

Use identical settings and predeclared family-program seed with reference and
alternative, assert exact trade/equity equality on every paired pass, alternate
execution order; no validation or final test outputs. The total measured
scalar/event ratio must be at least 1.10 on the target workload, with no
meaningful regression in dense programs, before considering integration into
training. Any parity failure is a blocker. Keep default CPU reference for
validation. Only integrate after confirming the active experiment is complete
and preserving its code, report configuration, and checkpoint compatibility.
