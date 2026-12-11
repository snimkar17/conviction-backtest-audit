"""Strategies to audit. Replace PLACEHOLDER with the real Conviction strategy."""

import pandas as pd

from audit import Strategy


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def rsi_dip(prices: pd.DataFrame, p: dict) -> pd.Series:
    """Buy when RSI drops below `entry`, sell when it rises above `exit`."""
    r = rsi(prices["Close"], p["n"])
    pos, held = [], 0.0
    for v in r.values:
        if held == 0 and v < p["entry"]:
            held = 1.0
        elif held == 1 and v > p["exit"]:
            held = 0.0
        pos.append(held)
    return pd.Series(pos, index=prices.index)


def above_ma(prices: pd.DataFrame, p: dict) -> pd.Series:
    c = prices["Close"]
    return (c > c.rolling(p["n"]).mean()).astype(float)


# Engine test only: an agent-style search over RSI dip-buying settings.
PLACEHOLDER = Strategy(
    name="RSI dip buyer (engine test)",
    description="Buy SPY when RSI is oversold, sell when it recovers.",
    ticker="SPY",
    signal=rsi_dip,
    grid={"n": [2, 3, 5, 7, 10, 14], "entry": [5, 10, 15, 20, 25, 30], "exit": [50, 60, 70, 80]},
    chosen={"n": 2, "entry": 10, "exit": 70},
)

BASELINE = Strategy(
    name="Above 200-day average",
    description="Hold SPY while it closes above its 200-day average.",
    ticker="SPY",
    signal=above_ma,
    grid={"n": [200]},
    chosen={"n": 200},
)


def breakout(prices: pd.DataFrame, p: dict) -> pd.Series:
    """Buy when the close breaks above its prior `n`-day high.
    Exit when the close falls below its `exit_ma`-day average or `stop` below the
    highest close since entry (trailing stop; 0 = none)."""
    c = prices["Close"]
    hi = c.rolling(p["n"]).max().shift(1)
    ma = c.rolling(p["exit_ma"]).mean()
    pos, held, peak = [], 0.0, 0.0
    for price, h, m in zip(c.values, hi.values, ma.values):
        if held == 0 and h == h and price > h:
            held, peak = 1.0, price
        elif held == 1:
            peak = max(peak, price)
            if (m == m and price < m) or (p["stop"] and price < peak * (1 - p["stop"])):
                held = 0.0
        pos.append(held)
    return pd.Series(pos, index=prices.index)


# The example on convictiontrade.ai: "Chip stocks broke out and the news turned
# positive. Bought $500 of SMH." Backtest shown: 2021-2026, +38%, 61% win, -9% max drop.
# Only the breakout half can be rebuilt: there is no point-in-time news data here.
SMH_BREAKOUT = Strategy(
    name="Chip-stock breakout (rebuilt from the Conviction homepage)",
    description="Buy SMH when it breaks above its recent high; exit on a trend break or trailing stop.",
    ticker="SMH",
    signal=breakout,
    grid={"n": [10, 20, 50, 100], "exit_ma": [10, 20, 50], "stop": [0, 0.05, 0.08, 0.10]},
    chosen={"n": 20, "exit_ma": 20, "stop": 0.08},
    claimed={"total_return": 0.38, "win_rate": 0.61, "max_drawdown": -0.09,
             "period": "2021-2026"},
)
