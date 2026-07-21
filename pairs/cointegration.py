"""Screen a universe of price series for cointegrated pairs.

Two independent random walks will usually drift apart forever; two
cointegrated series share a common stochastic trend, so the *spread*
between them (price_a - hedge_ratio * price_b) is stationary even though
neither series is on its own. That stationary spread is what a mean-
reversion pairs trade actually bets on reverting to its mean -- trading
z-score extremes on two merely-correlated (not cointegrated) tickers has
no statistical reason to revert at all.

Two independent tests are used because they can disagree, and disagreement
is itself informative:
- Engle-Granger (`engle_granger_test`): OLS-regress one series on the other,
  then test the regression residual for a unit root. Simple, but
  order-dependent -- regressing A on B vs B on A can give different results
  -- and only ever tests for a single cointegrating relationship.
- Johansen (`johansen_test`): a VECM-based multivariate test that doesn't
  require picking which series is the regressor. More robust, at the cost
  of being harder to reason about (eigenvalues/eigenvectors instead of a
  single p-value).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

_JOHANSEN_SIGNIFICANCE_COLUMNS = {0.10: 0, 0.05: 1, 0.01: 2}


@dataclass
class CointegrationResult:
    ticker_a: str
    ticker_b: str
    pvalue: float
    hedge_ratio: float
    """beta in price_a = alpha + beta * price_b + stationary_residual."""
    is_cointegrated: bool


def _estimate_hedge_ratio(price_a: pd.Series, price_b: pd.Series) -> float:
    x = add_constant(price_b.to_numpy())
    model = OLS(price_a.to_numpy(), x).fit()
    return float(model.params[1])


def engle_granger_test(
    ticker_a: str, price_a: pd.Series, ticker_b: str, price_b: pd.Series, significance: float = 0.05
) -> CointegrationResult:
    _score, pvalue, _crit = coint(price_a, price_b)
    hedge_ratio = _estimate_hedge_ratio(price_a, price_b)
    return CointegrationResult(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        pvalue=float(pvalue),
        hedge_ratio=hedge_ratio,
        is_cointegrated=pvalue < significance,
    )


def screen_universe(prices: pd.DataFrame, significance: float = 0.05) -> list[CointegrationResult]:
    """Engle-Granger test on every pair of columns in `prices`, sorted by
    p-value ascending (most likely cointegrated first)."""
    results = [
        engle_granger_test(a, prices[a], b, prices[b], significance)
        for a, b in combinations(prices.columns, 2)
    ]
    return sorted(results, key=lambda r: r.pvalue)


def johansen_test(price_a: pd.Series, price_b: pd.Series, significance: float = 0.05) -> dict:
    """Johansen trace test for a cointegrating relationship between exactly
    two series. Returns whether the null of "no cointegration" is rejected
    at `significance`, plus the eigenvector-implied hedge ratio (normalized
    so `price_a`'s coefficient is 1, matching engle_granger_test's convention).
    """
    if significance not in _JOHANSEN_SIGNIFICANCE_COLUMNS:
        raise ValueError(f"significance must be one of {sorted(_JOHANSEN_SIGNIFICANCE_COLUMNS)}")

    df = pd.DataFrame({"a": price_a.to_numpy(), "b": price_b.to_numpy()})
    with warnings.catch_warnings():
        # statsmodels' own eigenvalue-ordering step casts a complex
        # intermediate to real internally for the 2-series case; the
        # discarded imaginary part is always ~0 here and not something
        # this code can avoid triggering.
        warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)
        result = coint_johansen(df.to_numpy(), det_order=0, k_ar_diff=1)

    col = _JOHANSEN_SIGNIFICANCE_COLUMNS[significance]
    trace_stat = float(result.lr1[0].real)
    critical_value = float(result.cvt[0, col])

    eigenvector = result.evec[:, 0]
    hedge_ratio = float((-eigenvector[1] / eigenvector[0]).real)

    return {
        "trace_stat": trace_stat,
        "critical_value": critical_value,
        "is_cointegrated": trace_stat > critical_value,
        "hedge_ratio": hedge_ratio,
    }
