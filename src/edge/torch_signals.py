"""Optional tensor signal backend; the CPU execution simulator remains authoritative.

Use float64 to preserve financial thresholds. Rolling reductions retain the
reference implementation for now (different reduction orders can change trades
at exact thresholds). Features are transferred once per evaluator/partition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .program import Expr, StrategyProgram, evaluate_expr, evaluate_program


class TorchSignalEvaluator:
    """Evaluate strategy expressions on a selected explicit Torch device."""

    def __init__(self, frame: pd.DataFrame, device: str, *, verify: bool = True):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install PyTorch to use the tensor signal backend") from exc
        if device not in {"cpu", "cuda"}:
            raise ValueError("Torch signal device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; check GPU, driver and PyTorch build")
        if not frame.index.is_monotonic_increasing:
            raise ValueError("Strategy evaluation requires chronological data")
        self.torch = torch
        self.frame = frame
        self.device = torch.device(device)
        self.verify = verify
        self._features = {}
        self.rolling_reference_calls = 0
        self.programs_evaluated = 0
        if device == "cuda":
            # Fail early if the installed binary cannot execute on this GPU.
            torch.ones(1, dtype=torch.float64, device=self.device).add_(1).cpu()

    def _numeric(self, values):
        return self.torch.as_tensor(np.array(values, dtype=np.float64, copy=True), device=self.device)

    def _shape(self, value, *, dtype=None):
        return self.torch.full((len(self.frame),), value, device=self.device,
                               dtype=dtype or self.torch.float64)

    def _shift(self, tensor, count):
        # Called on numeric tensors only; missing prefix is NaN, not zero.
        result = self.torch.full_like(tensor, float("nan"))
        if count < len(tensor):
            result[count:] = tensor[:-count]
        return result

    def _comparison(self, left, right, predicate):
        invalid = self.torch.isnan(left) | self.torch.isnan(right)
        return self.torch.where(invalid, -1, predicate(left, right).to(self.torch.int8)).to(self.torch.int8)

    def _expression(self, node: Expr, cache):
        if node in cache:
            return cache[node]
        t = self.torch
        op = node.op
        if op == "const":
            out = self._shape(float(node.value))
        elif op == "feature":
            if node.value not in self.frame.columns:
                raise ValueError(f"Missing strategy feature: {node.value}")
            if node.value not in self._features:
                self._features[node.value] = self._numeric(
                    pd.to_numeric(self.frame[node.value], errors="coerce").to_numpy(dtype=float)
                )
            out = self._features[node.value]
        elif op in {"rolling_mean", "rolling_std"}:
            # Preserve Pandas' exact rolling semantics until CUDA float64
            # reduction parity has been established on real data.
            out = self._numeric(evaluate_expr(node, self.frame).to_numpy(dtype=float))
            self.rolling_reference_calls += 1
        else:
            x = self._expression(node.args[0], cache)
            y = self._expression(node.args[1], cache) if len(node.args) == 2 else None
            if op == "add": out = x + y
            elif op == "sub": out = x - y
            elif op == "mul": out = x * y
            elif op == "div": out = x / t.where(y.abs() > 1e-12, y, float("nan"))
            elif op == "abs": out = x.abs()
            elif op == "min": out = t.minimum(x, y)
            elif op == "max": out = t.maximum(x, y)
            elif op == "lag": out = self._shift(x, int(node.value))
            elif op == "gt": out = self._comparison(x, y, t.gt)
            elif op == "lt": out = self._comparison(x, y, t.lt)
            elif op in {"cross_above", "cross_below"}:
                xp, yp = self._shift(x, 1), self._shift(y, 1)
                invalid = t.isnan(x) | t.isnan(y) | t.isnan(xp) | t.isnan(yp)
                cross = ((x > y) & (xp <= yp)) if op == "cross_above" else ((x < y) & (xp >= yp))
                out = t.where(invalid, -1, cross.to(t.int8)).to(t.int8)
            # Three-valued logic matches Pandas nullable booleans: -1 = NA.
            elif op == "and": out = t.where((x == 0) | (y == 0), 0, t.where((x == 1) & (y == 1), 1, -1)).to(t.int8)
            elif op == "or": out = t.where((x == 1) | (y == 1), 1, t.where((x == 0) & (y == 0), 0, -1)).to(t.int8)
            elif op == "not": out = t.where(x < 0, -1, 1 - x).to(t.int8)
            else: raise ValueError(f"Unsupported expression operation: {op}")
        cache[node] = out
        return out

    def __call__(self, program: StrategyProgram) -> pd.Series:
        t = self.torch
        with t.inference_mode():
            cache = {}
            long = self._expression(program.long_entry, cache) == 1
            short = self._expression(program.short_entry, cache) == 1
            values = (long.to(t.int8) - short.to(t.int8)).cpu().numpy()
        signal = pd.Series(values, index=self.frame.index, name="signal", dtype="int8")
        self.programs_evaluated += 1
        if self.verify:
            expected = evaluate_program(program, self.frame)
            if not signal.equals(expected):
                count = int((signal != expected).sum())
                raise RuntimeError(f"Torch/CPU signal parity failed on {count} bars for {program.fingerprint()}")
        return signal
