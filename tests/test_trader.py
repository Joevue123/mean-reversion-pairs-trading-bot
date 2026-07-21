import pytest

from pairs.trader import build_rebalance_orders, compute_target_shares


class FakePosition:
    def __init__(self, symbol, qty):
        self.symbol = symbol
        self.qty = qty


class FakeClient:
    def __init__(self, positions=None):
        self._positions = positions or []

    def get_all_positions(self):
        return self._positions


def test_compute_target_shares_long_spread():
    target_a, target_b = compute_target_shares(spread_position=1.0, shares_a=100.0, hedge_ratio=2.0)
    assert target_a == 100.0
    assert target_b == -200.0  # short B


def test_compute_target_shares_short_spread():
    target_a, target_b = compute_target_shares(spread_position=-1.0, shares_a=100.0, hedge_ratio=2.0)
    assert target_a == -100.0
    assert target_b == 200.0


def test_compute_target_shares_flat():
    target_a, target_b = compute_target_shares(spread_position=0.0, shares_a=100.0, hedge_ratio=2.0)
    assert target_a == 0.0
    assert target_b == 0.0


def test_build_orders_from_flat_account():
    client = FakeClient()
    orders = build_rebalance_orders(client, "A", 100.0, "B", -200.0)

    by_ticker = {o.ticker: o for o in orders}
    assert by_ticker["A"].side == "buy"
    assert by_ticker["A"].qty == pytest.approx(100.0)
    assert by_ticker["B"].side == "sell"
    assert by_ticker["B"].qty == pytest.approx(200.0)


def test_no_orders_when_already_at_target():
    client = FakeClient([FakePosition("A", 100.0), FakePosition("B", -200.0)])
    orders = build_rebalance_orders(client, "A", 100.0, "B", -200.0)
    assert orders == []


def test_only_the_leg_that_changed_gets_an_order():
    client = FakeClient([FakePosition("A", 100.0), FakePosition("B", -150.0)])
    orders = build_rebalance_orders(client, "A", 100.0, "B", -200.0)

    assert len(orders) == 1
    assert orders[0].ticker == "B"
    assert orders[0].side == "sell"
    assert orders[0].qty == pytest.approx(50.0)


def test_closing_a_position_produces_opposite_side_order():
    client = FakeClient([FakePosition("A", 100.0), FakePosition("B", -200.0)])
    orders = build_rebalance_orders(client, "A", 0.0, "B", 0.0)

    by_ticker = {o.ticker: o for o in orders}
    assert by_ticker["A"].side == "sell"
    assert by_ticker["A"].qty == pytest.approx(100.0)
    assert by_ticker["B"].side == "buy"
    assert by_ticker["B"].qty == pytest.approx(200.0)
