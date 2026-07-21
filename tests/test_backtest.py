import pandas as pd
import pytest

from pairs.backtest import backtest_pairs


def test_flat_position_has_zero_pnl():
    price_a = pd.Series([10.0, 11.0, 9.0, 12.0])
    price_b = pd.Series([5.0, 5.0, 5.0, 5.0])
    position = pd.Series([0.0, 0.0, 0.0, 0.0])

    result = backtest_pairs(price_a, price_b, hedge_ratio=1.0, spread_position=position)

    assert (result.pnl_per_bar == 0.0).all()
    assert result.equity.iloc[-1] == 0.0
    assert result.max_drawdown_usd == 0.0


def test_long_spread_pnl_matches_hand_calc():
    # A rises $1/bar, B flat -> spread widens $1/bar. Long spread (position=1,
    # lagged one bar) should earn shares_a * $1 per bar once held.
    price_a = pd.Series([100.0, 101.0, 102.0, 103.0])
    price_b = pd.Series([50.0, 50.0, 50.0, 50.0])
    position = pd.Series([1.0, 1.0, 1.0, 1.0])

    result = backtest_pairs(
        price_a, price_b, hedge_ratio=1.0, spread_position=position, shares_a=100.0
    )

    # bar 0: held=0 (lagged) -> pnl 0. bars 1-3: held=1 -> pnl = 100 * $1 = $100/bar.
    assert list(result.pnl_per_bar) == [0.0, 100.0, 100.0, 100.0]
    assert result.equity.iloc[-1] == pytest.approx(300.0)
    assert result.max_drawdown_usd == pytest.approx(0.0)  # monotonically up


def test_short_spread_profits_when_spread_narrows():
    price_a = pd.Series([100.0, 99.0, 98.0])
    price_b = pd.Series([50.0, 50.0, 50.0])
    position = pd.Series([-1.0, -1.0, -1.0])

    result = backtest_pairs(price_a, price_b, hedge_ratio=1.0, spread_position=position, shares_a=10.0)

    # bar1: held=-1, dA=-1 -> pnl = -1 * (10*-1 - 0) = 10 (profits as A falls while short spread)
    assert result.pnl_per_bar.iloc[1] == pytest.approx(10.0)


def test_max_drawdown_is_negative_dollars():
    price_a = pd.Series([100.0, 110.0, 90.0, 95.0])
    price_b = pd.Series([50.0, 50.0, 50.0, 50.0])
    position = pd.Series([1.0, 1.0, 1.0, 1.0])

    result = backtest_pairs(price_a, price_b, hedge_ratio=1.0, spread_position=position, shares_a=1.0)

    # equity: [0, 10, -10, -5] (diffs 10, -20, 5) -> peak 10, trough -10 -> dd = -20
    assert result.max_drawdown_usd == pytest.approx(-20.0)


def test_num_position_changes_counts_transitions():
    price_a = pd.Series([100.0] * 6)
    price_b = pd.Series([50.0] * 6)
    position = pd.Series([0.0, 1.0, 1.0, 0.0, -1.0, 0.0])

    result = backtest_pairs(price_a, price_b, hedge_ratio=1.0, spread_position=position)

    # held (lagged): [0, 0, 1, 1, 0, -1] -> changes at indices 2, 4, 5
    assert result.num_position_changes == 3
