# GPU migration — phase 1: training signal evaluation

The CPU execution simulator is the reference for fills, costs, stops, daily risk,
gaps, and reported validation. Moving Pandas wholesale to CUDA cannot safely
preserve those stateful semantics. The first separable stage is expression-tree
signal evaluation using cached float64 Torch tensors, exact directional signals,
and three-valued logic. Rolling reductions retain the reference implementation
until exact parity is demonstrated, avoiding threshold drift. All chronological
validation and final holdout evaluation remain on the CPU. No strategy or
acceptance threshold changes in this migration.

## Pascal hardware setup (GTX 1060)

A GTX 1060 is Pascal (compute capability 6.1). PyTorch 2.14 was the last release
with official CUDA 12.6 wheels supporting Pascal; the CUDA 13 builds do not
support it. Verify the installed driver and GPU before enabling CUDA. Install in
an isolated environment, not your existing working environment:

```powershell
py -3.13 -m venv .venv-torch
.\.venv-torch\Scripts\python.exe -m pip install -e ".[test]"
.\.venv-torch\Scripts\python.exe -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-torch\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA')"
.\.venv-torch\Scripts\python.exe -m pytest -q
```

Sources: [NVIDIA legacy compute capabilities](https://developer.nvidia.com/cuda/gpus/legacy), [PyTorch CUDA 12.6 release notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).

## Benchmark before switching

```powershell
.\.venv-torch\Scripts\python.exe scripts/benchmark_torch_signals.py --input data/EURUSD_M1.csv --timeframe H4 --device cuda --programs 100
```

Benchmark report includes initialization, CPU and tensor wall time, exact signal
parity, number of reference rolling operations, and explicit holdout isolation.
It never evaluates trading profitability. A CUDA request fails if unavailable;
no silent CPU fallback. A speedup in signals alone is not overall speedup.

## Research run

Add `--signal-backend torch-cuda` to a new island evolution run. It verifies
every tensor signal against the CPU reference before use; a mismatch aborts.
Keep `--final-test` off. Tensor runs use a distinct checkpoint signature. For a
benchmark-only run `--skip-torch-signal-parity` allows measuring speed, but the
final test is disabled and those results should not be considered verified.
Use separate output/checkpoint paths for CPU and tensor runs.

## Remaining work

1. Measure real-data performance on the actual device; validate all GPU tests.
2. Identify the dominant cost in the current CPU profile. Batch many independent
   candidate evaluations to reduce kernel launches and transfers. Use bounded
   memory batches on the 6 GB card.
3. Design a batched state machine for the execution simulator (spread/ask data,
   stop-first ambiguity, gaps, daily risk, commission, swap and deterministic
   trades). Compare every trade and metric with the unchanged reference, including
   edge cases; only then allow it for training.
4. Benchmark complete generations, not only numeric primitives. Retain the CPU
   implementation when it's faster or more reliable for a workload.
5. Treat repeated validation as development data; reserve an independent
   chronological holdout once the search protocol is frozen. No live trading.
