#!/usr/bin/env python3
"""End-to-end demo: screen a synthetic ETF universe for a cointegrated pair,
trade its spread's z-score, backtest it, and show what paper orders the
current signal would place.

    python demo.py

Uses a fake Alpaca client with an empty starting position by default, so
this runs without real credentials. Pass --live to build a real alpaca-py
TradingClient from APCA_API_KEY_ID / APCA_API_SECRET_KEY instead.
"""
import argparse
import os

import numpy as np
import pandas as pd

from pairs import (
    PairsConfig,
    backtest_pairs,
    build_rebalance_orders,
    compute_spread,
    compute_target_shares,
    compute_zscore,
    engle_granger_test,
    generate_spread_position,
    johansen_test,
    screen_universe,
    submit_orders,
)


class _FakePosition:
    def __init__(self, symbol, qty):
        self.symbol = symbol
        self.qty = qty


class _FakeClient:
    """Stands in for alpaca.trading.client.TradingClient in this demo."""

    def __init__(self, positions=None):
        self._positions = positions or []

    def get_all_positions(self):
        return self._positions


def _build_live_client():
    from alpaca.trading.client import TradingClient

    return TradingClient(os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"], paper=True)


def make_synthetic_universe(n_bars: int = 1500, seed: int = 11) -> pd.DataFrame:
    """XLE/XOP-style cointegrated pair (A, B) sharing a common trend, plus
    two unrelated tickers (E, F) so the screener has to pick the real pair
    out of noise rather than being handed it."""
    rng = np.random.default_rng(seed)
    common_trend = np.cumsum(rng.normal(0, 0.05, n_bars))
    price_a = 100 * np.exp(common_trend + rng.normal(0, 0.01, n_bars))
    price_b = 60 * np.exp(0.6 * common_trend + rng.normal(0, 0.01, n_bars))
    price_e = 80 * np.exp(np.cumsum(rng.normal(0, 0.05, n_bars)))
    price_f = 40 * np.exp(np.cumsum(rng.normal(0, 0.05, n_bars)))
    index = pd.date_range("2020-01-01", periods=n_bars, freq="D")
    return pd.DataFrame({"A": price_a, "B": price_b, "E": price_e, "F": price_f}, index=index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use a real Alpaca paper client instead of the fake one")
    parser.add_argument("--shares-a", type=float, default=100.0, help="position size in shares of the pair's A leg")
    args = parser.parse_args()

    prices = make_synthetic_universe()

    print("Cointegration screen (Engle-Granger, all pairs, ranked by p-value):")
    screen_results = screen_universe(prices)
    for r in screen_results:
        flag = "COINTEGRATED" if r.is_cointegrated else ""
        print(f"  {r.ticker_a}-{r.ticker_b}: p={r.pvalue:.4f}  hedge_ratio={r.hedge_ratio:.3f}  {flag}")

    best = screen_results[0]
    if not best.is_cointegrated:
        print("\nNo cointegrated pair found at the 5% level -- nothing to trade.")
        return

    johansen = johansen_test(prices[best.ticker_a], prices[best.ticker_b])
    print(
        f"\nBest pair: {best.ticker_a}-{best.ticker_b}  "
        f"(Engle-Granger p={best.pvalue:.4f}, Johansen {'confirms' if johansen['is_cointegrated'] else 'disagrees:'} "
        f"trace={johansen['trace_stat']:.1f} vs crit={johansen['critical_value']:.1f})"
    )

    config = PairsConfig(lookback=60, entry_z=2.0, exit_z=0.5, stop_z=4.0)
    spread = compute_spread(prices[best.ticker_a], prices[best.ticker_b], best.hedge_ratio)
    zscore = compute_zscore(spread, config.lookback)
    position = generate_spread_position(zscore, config)

    result = backtest_pairs(
        prices[best.ticker_a], prices[best.ticker_b], best.hedge_ratio, position, shares_a=args.shares_a
    )
    print(f"\nBacktest over {len(prices):,} bars, {result.num_position_changes} position changes:")
    print(f"  total P&L:      ${result.equity.iloc[-1]:,.2f}")
    print(f"  max drawdown:   ${result.max_drawdown_usd:,.2f}")
    print(f"  sharpe:         {result.sharpe:.2f}")

    current_zscore = zscore.iloc[-1]
    current_position = position.iloc[-1]
    print(f"\nCurrent z-score: {current_zscore:.2f}  ->  target spread position: {current_position:+.0f}")

    target_a, target_b = compute_target_shares(current_position, args.shares_a, best.hedge_ratio)
    client = _build_live_client() if args.live else _FakeClient()
    orders = build_rebalance_orders(client, best.ticker_a, target_a, best.ticker_b, target_b)

    if not orders:
        print("Already at target position -- no orders to place.")
        nonzero = position[position != 0]
        if not nonzero.empty:
            last_signal_date = nonzero.index[-1]
            last_signal_position = nonzero.iloc[-1]
            example_a, example_b = compute_target_shares(last_signal_position, args.shares_a, best.hedge_ratio)
            example_orders = build_rebalance_orders(_FakeClient(), best.ticker_a, example_a, best.ticker_b, example_b)
            print(
                f"\nFor illustration, here's what the most recent signal "
                f"({last_signal_date.date()}, position={last_signal_position:+.0f}) would have ordered "
                f"from a flat account:"
            )
            submit_orders(_FakeClient(), example_orders, live=False)
    else:
        print("Orders to reach target:")
        submit_orders(client, orders, live=args.live)


if __name__ == "__main__":
    main()
