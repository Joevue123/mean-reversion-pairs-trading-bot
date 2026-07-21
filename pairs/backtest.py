"""Dollar mark-to-market P&L for a pairs position.

vectorized-backtesting-engine (project #11 in this portfolio) isn't reused
here: it models a *percentage* return on a price level (position * pct_change
of Close), which assumes Close stays positive and a percentage move means
something. A spread crosses zero by construction and can go negative, so
percentage returns on it are meaningless -- what actually matters for a
pairs trade is the dollar P&L from holding `shares_a` shares of A against
`hedge_ratio * shares_a` shares of B, which is naturally additive, not
multiplicative. Small enough to write directly rather than force-fit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PairsBacktestResult:
    pnl_per_bar: pd.Series
    equity: pd.Series
    """Cumulative dollar P&L, starting at 0."""
    max_drawdown_usd: float
    sharpe: float
    num_position_changes: int


def backtest_pairs(
    price_a: pd.Series,
    price_b: pd.Series,
    hedge_ratio: float,
    spread_position: pd.Series,
    shares_a: float = 100.0,
    periods_per_year: int = 252,
) -> PairsBacktestResult:
    shares_b = hedge_ratio * shares_a
    d_a = price_a.diff().fillna(0.0)
    d_b = price_b.diff().fillna(0.0)

    # Lagged one bar, same no-lookahead convention as vectorized-backtesting-engine:
    # the position decided using bar t-1's data is what's held during bar t.
    held = spread_position.shift(1).fillna(0.0)
    pnl_per_bar = held * (shares_a * d_a - shares_b * d_b)
    equity = pnl_per_bar.cumsum()

    running_peak = equity.cummax()
    max_drawdown_usd = float((equity - running_peak).min())

    std = pnl_per_bar.std()
    sharpe = float(pnl_per_bar.mean() / std * np.sqrt(periods_per_year)) if std > 1e-12 else 0.0

    num_position_changes = int((held.diff().fillna(held.iloc[0]) != 0).sum())

    return PairsBacktestResult(
        pnl_per_bar=pnl_per_bar,
        equity=equity,
        max_drawdown_usd=max_drawdown_usd,
        sharpe=sharpe,
        num_position_changes=num_position_changes,
    )
