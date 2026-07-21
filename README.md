# Mean-Reversion Pairs Trading Bot

Directional strategies are exposed to market beta — if the market drops 5%, a long
book drops with it regardless of how good the underlying signal was. A cointegrated
pairs trade isolates a *relative-value* edge instead: go long the cheap leg and short
the rich leg in a hedge-ratio-weighted amount, and the position is roughly market-
neutral — it makes money if the pair's relationship reverts, largely independent of
which direction the broader market moves.

Screens a universe for cointegration (Engle-Granger and Johansen), trades the
resulting spread's z-score, and can place the paired orders through Alpaca paper
trading.

## Setup

```bash
cp .env.example .env   # fill in APCA_API_KEY_ID / APCA_API_SECRET_KEY if using --live
pip install -r requirements-dev.txt
```

## Usage

```bash
python demo.py                      # fake Alpaca client, no credentials needed
python demo.py --live               # real Alpaca paper account
python demo.py --shares-a 250       # size the A leg to 250 shares (B leg = 250 * hedge_ratio)
```

Library usage:

```python
from pairs import screen_universe, johansen_test, compute_spread, compute_zscore, \
    PairsConfig, generate_spread_position, backtest_pairs

# prices: DataFrame, one column per ticker, aligned dates
best = screen_universe(prices)[0]   # sorted by Engle-Granger p-value ascending
johansen_test(prices[best.ticker_a], prices[best.ticker_b])  # independent cross-check

spread = compute_spread(prices[best.ticker_a], prices[best.ticker_b], best.hedge_ratio)
zscore = compute_zscore(spread, lookback=60)
position = generate_spread_position(zscore, PairsConfig(entry_z=2.0, exit_z=0.5, stop_z=4.0))

result = backtest_pairs(prices[best.ticker_a], prices[best.ticker_b], best.hedge_ratio, position)
```

## How it works

1. **Screen for cointegration** (`pairs/cointegration.py`) — Engle-Granger
   (`screen_universe`) tests every pair in the universe by regressing one series on
   the other and testing the residual for a unit root; ranked by p-value, not just a
   pass/fail cutoff, because random-walk pairs produce spurious low p-values often
   enough that ranking matters (the demo below hits this directly). Johansen
   (`johansen_test`) is a second, order-independent test used to confirm the winner
   rather than as the primary screen, since it only handles one pair at a time.
2. **Build the spread and z-score** (`pairs/strategy.py`) — `spread = price_a -
   hedge_ratio * price_b`, then a rolling z-score of that spread.
3. **Generate a position** — enter when `|z| >= entry_z`, exit on reversion to
   `|z| <= exit_z`, hard-stop on further divergence past `|z| >= stop_z` (the
   cointegrating relationship may have broken down, not just be stretched). Re-entry
   is deliberately delayed to the bar after an exit, never the same bar.
4. **Backtest in dollars, not percent** (`pairs/backtest.py`) — deliberately *not*
   built on [`vectorized-backtesting-engine`](https://github.com/Joevue123/vectorized-backtesting-engine)
   (project #11 in this portfolio): that engine models a percentage return on a price
   level, which assumes the "price" stays positive — a spread crosses zero by
   construction. P&L here is additive dollars from holding `shares_a` shares of A
   against `hedge_ratio * shares_a` shares of B, not a compounding percentage.
5. **Size and place orders** (`pairs/trader.py`) — no database: the target quantity
   for each leg is diffed against the account's *actual current* Alpaca position
   every run, so rebalancing is idempotent with no persistent state to keep in sync.

## Demo output

`demo.py` builds a synthetic 4-ticker universe — a genuinely cointegrated pair (A, B,
sharing a common stochastic trend) plus two unrelated tickers (E, F) — so the
screener has to find the real relationship rather than being handed it:

```
Cointegration screen (Engle-Granger, all pairs, ranked by p-value):
  A-B: p=0.0000  hedge_ratio=3.553  COINTEGRATED
  A-F: p=0.0103  hedge_ratio=0.822  COINTEGRATED
  B-F: p=0.0161  hedge_ratio=0.231  COINTEGRATED
  A-E: p=0.0696  hedge_ratio=-0.001
  B-E: p=0.1089  hedge_ratio=-0.000
  E-F: p=0.8312  hedge_ratio=-9.117

Best pair: A-B  (Engle-Granger p=0.0000, Johansen confirms trace=124.8 vs crit=15.5)

Backtest over 1,500 bars, 111 position changes:
  total P&L:      $58,252.40
  max drawdown:   $-2,004.18
  sharpe:         2.55

Current z-score: -0.10  ->  target spread position: +0
Already at target position -- no orders to place.

For illustration, here's what the most recent signal (2024-02-07, position=+1) would have ordered
from a flat account:
[ORDER] BUY 100 A
[ORDER] SELL 355.261 B
```

Two things worth calling out rather than glossing over:

- **A-F and B-F show up "COINTEGRATED" too, and they aren't really.** E and F are
  independent random walks with no relationship to A, B, or each other — this is the
  well-documented spurious-regression problem with random walks, not a bug. It's
  exactly why `screen_universe` ranks by p-value instead of just filtering on a
  threshold: A-B's p=0.0000 is decisively lower than the noise pairs' ~0.01-0.02, and
  Johansen's much larger margin (trace 124.8 vs. critical 15.5, against A-F/B-F which
  don't clear Johansen's bar at all) adds a second, differently-constructed opinion
  before committing capital to a pair.
- **This backtest is in-sample.** The hedge ratio is estimated from the same data the
  strategy is then scored on, which flatters the result — a real deployment should
  re-estimate the hedge ratio and re-screen for cointegration on a rolling basis
  (the pair can decouple over time even if it was genuinely cointegrated historically),
  which is exactly the rolling train/test structure
  [`walk-forward-optimization-framework`](https://github.com/Joevue123/walk-forward-optimization-framework)
  (project #12) provides. Wiring the two together is a natural next step, not done here.

## Tests

```bash
pytest -v
```

- `test_cointegration.py` — Engle-Granger and Johansen both correctly identify a
  constructed cointegrated pair (known true hedge ratio) and both correctly pass on
  independent random walks (seed chosen with a verified wide margin on both tests,
  since random-walk pairs are occasionally spuriously "significant" by chance);
  `screen_universe` ranks the real pair first even when a noise pair spuriously
  qualifies too.
- `test_strategy.py` — entry/exit/stop-out state transitions traced by hand, NaN
  warmup handling, and that re-entry never happens on the same bar as an exit.
- `test_backtest.py` — dollar P&L, max drawdown, and position-change counting against
  hand-computed examples.
- `test_trader.py` — target share sizing for long/short/flat spread positions, and
  that rebalancing only orders the legs that actually changed.
