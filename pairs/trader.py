"""Turns a target spread position into paired Alpaca orders.

No database: the target share count for each leg is derived fresh from the
account's *actual current* position every run (via `client.get_all_positions()`),
so rebalancing is idempotent -- running this twice in a row with an unchanged
signal places zero orders the second time, with no persistent state to keep
in sync.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LegOrder:
    ticker: str
    side: str
    """"buy" or "sell"."""
    qty: float
    """Always positive."""


def compute_target_shares(
    spread_position: float, shares_a: float, hedge_ratio: float
) -> tuple[float, float]:
    """spread_position: +1 (long spread: long A, short B), -1 (short spread),
    or 0 (flat). Returns (target_shares_a, target_shares_b), signed
    (positive = long, negative = short)."""
    target_a = spread_position * shares_a
    target_b = -spread_position * shares_a * hedge_ratio
    return target_a, target_b


def _current_qty(client, ticker: str) -> float:
    for p in client.get_all_positions():
        if p.symbol == ticker:
            return float(p.qty)
    return 0.0


def build_rebalance_orders(
    client, ticker_a: str, target_qty_a: float, ticker_b: str, target_qty_b: float, min_qty: float = 1e-6
) -> list[LegOrder]:
    """Diff the target position in each leg against the account's actual
    current position and return only the orders needed to close the gap."""
    orders = []
    for ticker, target in [(ticker_a, target_qty_a), (ticker_b, target_qty_b)]:
        delta = target - _current_qty(client, ticker)
        if abs(delta) < min_qty:
            continue
        orders.append(LegOrder(ticker=ticker, side="buy" if delta > 0 else "sell", qty=abs(delta)))
    return orders


def submit_orders(client, orders: list[LegOrder], live: bool) -> None:
    for order in orders:
        if live:
            from alpaca.trading.enums import OrderSide, TimeInForce
            from alpaca.trading.requests import MarketOrderRequest

            request = MarketOrderRequest(
                symbol=order.ticker,
                qty=order.qty,
                side=OrderSide.BUY if order.side == "buy" else OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            client.submit_order(request)
        print(f"[ORDER] {order.side.upper()} {order.qty:g} {order.ticker}")
