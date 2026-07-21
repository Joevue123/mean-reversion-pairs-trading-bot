"""Spread construction and z-score entry/exit rules for a cointegrated pair."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PairsConfig:
    lookback: int = 60
    """Rolling window for the spread's mean/std used to compute the z-score."""
    entry_z: float = 2.0
    """Enter when |z| crosses this threshold."""
    exit_z: float = 0.5
    """Exit once the spread has reverted to within this of its rolling mean."""
    stop_z: float = 4.0
    """Hard stop if the spread keeps diverging past this -- the cointegrating
    relationship may have broken down, not just be temporarily stretched."""


def compute_spread(price_a: pd.Series, price_b: pd.Series, hedge_ratio: float) -> pd.Series:
    return price_a - hedge_ratio * price_b


def compute_zscore(spread: pd.Series, lookback: int) -> pd.Series:
    mean = spread.rolling(lookback).mean()
    std = spread.rolling(lookback).std()
    return (spread - mean) / std


def generate_spread_position(zscore: pd.Series, config: PairsConfig) -> pd.Series:
    """Target spread position per bar: +1 = long spread (long A, short B),
    -1 = short spread (short A, long B), 0 = flat.

    A high z-score means A is rich relative to B -> bet on convergence by
    shorting the spread; a low z-score means A is cheap relative to B -> go
    long the spread. Exit is evaluated on the bar *after* an exit/stop fires
    (no same-bar re-entry), which is a deliberate simplification, not a bug.
    """
    z = zscore.to_numpy()
    position = np.zeros(len(z))
    state = 0.0

    for i in range(len(z)):
        zi = z[i]
        if np.isnan(zi):
            state = 0.0
        elif state == 0.0:
            if zi >= config.entry_z:
                state = -1.0
            elif zi <= -config.entry_z:
                state = 1.0
        elif state == 1.0:
            if zi >= -config.exit_z or zi <= -config.stop_z:
                state = 0.0
        elif state == -1.0:
            if zi <= config.exit_z or zi >= config.stop_z:
                state = 0.0
        position[i] = state

    return pd.Series(position, index=zscore.index)
