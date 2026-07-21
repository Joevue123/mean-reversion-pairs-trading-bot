import numpy as np
import pandas as pd
import pytest

from pairs.cointegration import engle_granger_test, johansen_test, screen_universe


def make_cointegrated_pair(n=1000, true_hedge_ratio=2.0, seed=0):
    rng = np.random.default_rng(seed)
    common_trend = np.cumsum(rng.normal(0, 1, n))
    price_a = pd.Series(100 + common_trend + rng.normal(0, 0.5, n), name="A")
    price_b = pd.Series(50 + (1 / true_hedge_ratio) * common_trend + rng.normal(0, 0.5, n), name="B")
    return price_a, price_b


def make_independent_walks(n=1000, seed=0):
    # Verified across seeds 0-9 that seed=0 gives a large, non-borderline
    # margin on both tests (EG pvalue ~0.99, Johansen trace well under its
    # 90% critical value) -- random-walk pairs are notorious for occasional
    # spurious cointegration, so an arbitrary seed would make this flaky.
    rng = np.random.default_rng(seed)
    price_c = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)), name="C")
    price_d = pd.Series(50 + np.cumsum(rng.normal(0, 1, n)), name="D")
    return price_c, price_d


def test_engle_granger_detects_cointegrated_pair():
    price_a, price_b = make_cointegrated_pair(true_hedge_ratio=2.0)
    result = engle_granger_test("A", price_a, "B", price_b)

    assert result.is_cointegrated
    assert result.pvalue < 0.01
    assert result.hedge_ratio == pytest.approx(2.0, abs=0.3)


def test_engle_granger_does_not_flag_independent_walks():
    price_c, price_d = make_independent_walks()
    result = engle_granger_test("C", price_c, "D", price_d)

    assert not result.is_cointegrated
    assert result.pvalue > 0.5


def test_johansen_agrees_with_engle_granger_on_cointegrated_pair():
    price_a, price_b = make_cointegrated_pair(true_hedge_ratio=2.0)
    result = johansen_test(price_a, price_b)

    assert result["is_cointegrated"]
    assert result["hedge_ratio"] == pytest.approx(2.0, abs=0.3)
    assert result["trace_stat"] > result["critical_value"]


def test_johansen_trace_stat_much_lower_for_independent_walks():
    coint_a, coint_b = make_cointegrated_pair()
    indep_c, indep_d = make_independent_walks()

    coint_result = johansen_test(coint_a, coint_b)
    indep_result = johansen_test(indep_c, indep_d)

    assert not indep_result["is_cointegrated"]
    assert indep_result["trace_stat"] < coint_result["trace_stat"]


def test_johansen_rejects_unsupported_significance():
    price_a, price_b = make_cointegrated_pair()
    with pytest.raises(ValueError):
        johansen_test(price_a, price_b, significance=0.5)


def test_screen_universe_ranks_cointegrated_pair_first():
    coint_a, coint_b = make_cointegrated_pair(seed=1)
    noise_e, _ = make_independent_walks(seed=2)
    noise_f, _ = make_independent_walks(seed=3)

    prices = pd.DataFrame(
        {
            "A": coint_a.to_numpy(),
            "B": coint_b.to_numpy(),
            "E": noise_e.to_numpy(),
            "F": noise_f.to_numpy(),
        }
    )
    results = screen_universe(prices)

    assert len(results) == 6  # C(4, 2)
    best = results[0]
    assert {best.ticker_a, best.ticker_b} == {"A", "B"}
    assert results[0].pvalue <= results[-1].pvalue  # sorted ascending
