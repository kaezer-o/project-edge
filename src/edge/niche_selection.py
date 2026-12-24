"""Causal, training-only habitat resource competition for program islands."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ecology import classify_habitats, fit_habitat_model
from .pattern_recognition import add_morphology_features

NICHE_AXES = ("habitat_regime", "habitat_volatility", "habitat_structure")
NICHE_VERSION = 1
MIN_ERA_TRADES = 10
SHRINKAGE_TRADES = 20


class TrainingNiches:
    """First training third calibrates thresholds; later two thirds test niches.

    No validation, test, or entry-candle features may reach this evaluator.
    Niche scores are conservative shrunken worst-era net R per trade.
    """

    def __init__(self, train: pd.DataFrame):
        self.index = train.index
        if not isinstance(self.index, pd.DatetimeIndex) or self.index.tz is None:
            raise ValueError("Niche training needs timezone-aware timestamps")
        if not self.index.is_unique or not self.index.is_monotonic_increasing:
            raise ValueError("Niche training needs unique sorted timestamps")
        featured = add_morphology_features(train)
        eras = np.array_split(np.arange(len(train)), 3)
        self.calibration_end = len(eras[0])
        self.era2_end = self.calibration_end + len(eras[1])
        self.model = fit_habitat_model(featured, fit_end=self.calibration_end)
        self.labels = classify_habitats(featured, self.model).loc[:, list(NICHE_AXES)].to_numpy()
        self.valid = (self.labels != "unknown").all(axis=1)

    def scores(self, trades: pd.DataFrame) -> dict[str, float]:
        if trades.empty:
            return {}
        entries = pd.DatetimeIndex(pd.to_datetime(trades["entry_time"], utc=True))
        exits = pd.DatetimeIndex(pd.to_datetime(trades["exit_time"], utc=True))
        result = pd.to_numeric(trades["net_r"], errors="raise").to_numpy(float)
        if not np.isfinite(result).all() or entries.isna().any() or exits.isna().any():
            raise ValueError("Training niche trades must be finite and timestamped")
        # Entries execute on the next row: never use entry candle regime.
        positions = self.index.get_indexer(entries) - 1
        if (positions < -1).any():
            raise ValueError("Trade entry not found in training index")
        exit_positions = self.index.get_indexer(exits)
        if (exit_positions < positions + 1).any():
            raise ValueError("Trade exit must exist on or after entry")
        # Exclude positions whose realized outcome belongs to the next era.
        usable = (positions >= self.calibration_end) & ((positions >= self.era2_end) | (exit_positions < self.era2_end))
        pos = positions[usable]
        values = result[usable]
        valid = self.valid[pos]
        pos, values = pos[valid], values[valid]
        early = pos < self.era2_end
        scores = {}
        for axis, col in enumerate(NICHE_AXES):
            labels = self.labels[pos, axis]
            for label in sorted(set(labels)):
                score = []
                for era_mask in (early, ~early):
                    r = values[(labels == label) & era_mask]
                    if len(r) < MIN_ERA_TRADES:
                        break
                    score.append(float(np.sum(r) / (len(r) + SHRINKAGE_TRADES)))
                if len(score) == 2 and min(score) > 0:
                    scores[f"{col}:{label}"] = min(score)
        return scores
