import numpy as np
import pandas as pd
import pytest

from pairs.strategy import PairsConfig, compute_spread, compute_zscore, generate_spread_position


def test_compute_spread():
    price_a = pd.Series([10.0, 12.0, 14.0])
    price_b = pd.Series([5.0, 5.0, 5.0])
    spread = compute_spread(price_a, price_b, hedge_ratio=2.0)
    pd.testing.assert_series_equal(spread, pd.Series([0.0, 2.0, 4.0]))


def test_compute_zscore_matches_manual_rolling_calc():
    spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    z = compute_zscore(spread, lookback=3)

    window = spread.iloc[3:6]  # bars 3,4,5 -> mean/std of [4,5,100]
    expected_last = (100.0 - window.mean()) / window.std()
    assert z.iloc[5] == pytest.approx(expected_last)
    assert z.iloc[:2].isna().all()  # rolling(3) needs 3 points


def test_position_enters_on_entry_threshold_and_exits_on_reversion():
    # z: warmup(nan-ish via flat 0s below threshold), dive to -3 (enter long
    # spread), hold, revert to 0 (exit), stay flat.
    z = pd.Series([0.0, 0.0, -3.0, -3.0, -1.0, -0.2, -0.2])
    position = generate_spread_position(z, PairsConfig(entry_z=2.0, exit_z=0.5, stop_z=4.0))

    assert list(position) == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]


def test_position_enters_short_spread_on_high_zscore():
    z = pd.Series([0.0, 3.0, 3.0, 0.2])
    position = generate_spread_position(z, PairsConfig(entry_z=2.0, exit_z=0.5, stop_z=4.0))

    assert list(position) == [0.0, -1.0, -1.0, 0.0]


def test_position_stops_out_on_runaway_divergence():
    # entered long spread at z=-3, but instead of reverting it keeps falling
    # past the stop -- should flatten rather than stay long hoping. z then
    # moderates to -1 (between -entry_z and 0) so it doesn't immediately
    # re-enter on the next bar, keeping this test focused on the stop-out.
    z = pd.Series([0.0, -3.0, -3.5, -5.0, -1.0])
    position = generate_spread_position(z, PairsConfig(entry_z=2.0, exit_z=0.5, stop_z=4.0))

    assert list(position) == [0.0, 1.0, 1.0, 0.0, 0.0]


def test_nan_zscore_forces_flat():
    z = pd.Series([np.nan, np.nan, -3.0])
    position = generate_spread_position(z, PairsConfig())
    assert list(position[:2]) == [0.0, 0.0]


def test_no_reentry_same_bar_as_exit():
    # z jumps straight from -3 (long) to +3 (would-be short entry) in one
    # bar; exit fires but re-entry waits for the next bar, not the same one.
    z = pd.Series([0.0, -3.0, 3.0, 3.0])
    position = generate_spread_position(z, PairsConfig(entry_z=2.0, exit_z=0.5, stop_z=4.0))

    assert list(position) == [0.0, 1.0, 0.0, -1.0]
