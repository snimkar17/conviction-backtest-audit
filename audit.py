"""Backtest integrity audit.

Takes a strategy (a function from prices to daily positions, plus a grid of the
settings that were tried) and runs four checks that decide whether its backtest
can be trusted:

  1. Realistic execution: trade on the next bar, pay costs.
  2. Luck: deflated Sharpe ratio, corrected for how many settings were tried.
  3. Unseen data: pick settings on early years, test on later ones.
  4. Benchmark: does it beat simply holding the market, after risk?

Each check returns pass / warn / fail and the numbers behind it. The verdict is
green, yellow or red.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649


# ---------------------------------------------------------------- data

def load_prices(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Daily OHLCV, adjusted for splits and dividends (total return)."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    if df.empty:
        raise ValueError(f"no data for {ticker}")
    return df


# ---------------------------------------------------------------- backtest

def run_backtest(prices: pd.DataFrame, position: pd.Series, *, lag: int = 1,
                 cost_bps: float = 0.0) -> pd.Series:
    """Daily strategy returns.

    `position[t]` is decided from data up to the close of day t.
    lag=1 earns the return from close t to close t+1 (realistic).
    lag=0 earns the return into close t, which uses the close it was decided on:
    that is look-ahead, and it is how many quick backtests are written.
    cost_bps is charged on every unit of position change, per side.
    """
    asset_ret = prices["Close"].pct_change().fillna(0.0)
    pos = position.reindex(prices.index).fillna(0.0)
    held = pos.shift(lag).fillna(0.0) if lag else pos
    turnover = held.diff().abs().fillna(held.abs())
    return held * asset_ret - turnover * cost_bps / 1e4


def trades(position: pd.Series, returns: pd.Series, lag: int = 1) -> list[float]:
    """Return of each trade (a run of non-zero position)."""
    held = position.shift(lag).fillna(0.0) if lag else position
    out, cur, in_trade, prev = [], 1.0, False, 0.0
    for p, r in zip(held.values, returns.values):
        if p != 0 and (not in_trade or np.sign(p) != np.sign(prev)):
            if in_trade:
                out.append(cur - 1)
            cur, in_trade = 1.0, True
        if p == 0 and in_trade:
            out.append(cur - 1)
            in_trade = False
        if in_trade:
            cur *= 1 + r
        prev = p
    if in_trade:
        out.append(cur - 1)
    return out


def metrics(returns: pd.Series, trade_list: list[float] | None = None) -> dict:
    r = returns.dropna()
    years = len(r) / TRADING_DAYS
    equity = (1 + r).cumprod()
    total = equity.iloc[-1] - 1
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 and equity.iloc[-1] > 0 else -1.0
    vol = r.std() * math.sqrt(TRADING_DAYS)
    sharpe = r.mean() / r.std() * math.sqrt(TRADING_DAYS) if r.std() > 0 else 0.0
    dd = (equity / equity.cummax() - 1).min()
    m = {"total_return": total, "cagr": cagr, "vol": vol, "sharpe": sharpe,
         "max_drawdown": dd, "years": years}
    if trade_list is not None:
        t = np.array(trade_list)
        m["n_trades"] = int(len(t))
        m["win_rate"] = float((t > 0).mean()) if len(t) else 0.0
        wins, losses = t[t > 0], t[t <= 0]
        m["avg_win"] = float(wins.mean()) if len(wins) else 0.0
        m["avg_loss"] = float(losses.mean()) if len(losses) else 0.0
    return {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in m.items()}


# ---------------------------------------------------------------- strategy spec

@dataclass
class Strategy:
    name: str
    description: str
    ticker: str
    signal: Callable[[pd.DataFrame, dict], pd.Series]  # (prices, params) -> position
    grid: dict[str, list]            # every setting the agent (or user) tried
    chosen: dict                     # the setting that was shown to the user
    claimed: dict = field(default_factory=dict)  # numbers the product displayed

    def combos(self) -> list[dict]:
        keys = list(self.grid)
        return [dict(zip(keys, v)) for v in itertools.product(*self.grid.values())]


# ---------------------------------------------------------------- checks

def deflated_sharpe(returns: pd.Series, trial_sharpes: list[float]) -> dict:
    """Bailey & Lopez de Prado (2014). All Sharpes in per-period (daily) units."""
    r = returns.dropna()
    T = len(r)
    sr = r.mean() / r.std() if r.std() > 0 else 0.0
    n = max(len(trial_sharpes), 1)
    var_sr = float(np.var(trial_sharpes, ddof=1)) if n > 1 else 0.0
    if n > 1 and var_sr > 0:
        sr0 = math.sqrt(var_sr) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n)
                                   + EULER_GAMMA * norm.ppf(1 - 1 / (n * math.e)))
    else:
        sr0 = 0.0
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3  # pandas gives excess kurtosis
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    dsr = norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom)
    psr = norm.cdf(sr * math.sqrt(T - 1) / denom)  # vs zero, no trial correction
    return {"n_trials": n, "sharpe_annual": sr * math.sqrt(TRADING_DAYS),
            "luck_hurdle_annual": sr0 * math.sqrt(TRADING_DAYS),
            "prob_real_ignoring_trials": psr, "prob_real_deflated": dsr}


def block_bootstrap_beat(strat: pd.Series, bench: pd.Series, n: int = 2000,
                         block: int = 20, seed: int = 7) -> float:
    """Share of resampled histories where the strategy's Sharpe beats the benchmark's."""
    rng = np.random.default_rng(seed)
    s, b = strat.values, bench.values
    T = len(s)
    starts_needed = math.ceil(T / block)
    wins = 0
    for _ in range(n):
        starts = rng.integers(0, T - block, starts_needed)
        idx = (starts[:, None] + np.arange(block)).ravel()[:T]
        ss, bb = s[idx], b[idx]
        sr_s = ss.mean() / ss.std() if ss.std() > 0 else 0
        sr_b = bb.mean() / bb.std() if bb.std() > 0 else 0
        wins += sr_s > sr_b
    return wins / n


def audit(strategy: Strategy, start: str, end: str | None = None, *,
          cost_bps: float = 5.0, split: float = 0.6) -> dict:
    prices = load_prices(strategy.ticker, start, end)
    bench_ret = prices["Close"].pct_change().fillna(0.0)

    pos = strategy.signal(prices, strategy.chosen)
    same_bar = run_backtest(prices, pos, lag=0, cost_bps=0)          # look-ahead
    ideal = run_backtest(prices, pos, lag=1, cost_bps=0)             # next bar, free
    real = run_backtest(prices, pos, lag=1, cost_bps=cost_bps)       # next bar, costs
    delayed = run_backtest(prices, pos, lag=2, cost_bps=cost_bps)    # one more day late
    m_same = metrics(same_bar, trades(pos, bench_ret, lag=0))
    m_ideal = metrics(ideal, trades(pos, bench_ret, lag=1))
    m_real = metrics(real, trades(pos, bench_ret, lag=1))
    m_delayed = metrics(delayed, trades(pos, bench_ret, lag=2))
    m_bench = metrics(bench_ret)

    # 1. Execution: how much of the shown result survives costs and a day's delay.
    # "Shown" is what the product displayed, if given, else the frictionless backtest.
    shown_cagr = strategy.claimed.get("cagr", m_ideal["cagr"])
    worst = min(m_real["cagr"], m_delayed["cagr"])
    kept = worst / shown_cagr if shown_cagr > 0 else 0.0
    c1 = "pass" if kept >= 0.7 else "warn" if kept >= 0.3 else "fail"

    # 2. Luck, given every setting tried (all run realistically)
    combos = strategy.combos()
    trial_rets = [run_backtest(prices, strategy.signal(prices, p), lag=1, cost_bps=cost_bps)
                  for p in combos]
    trial_sr = [r.mean() / r.std() if r.std() > 0 else 0.0 for r in trial_rets]
    ds = deflated_sharpe(real, trial_sr)
    c2 = "pass" if ds["prob_real_deflated"] >= 0.95 else "warn" if ds["prob_real_deflated"] >= 0.5 else "fail"

    # 3. Unseen data: choose the best setting on early years, test it on later ones
    cut = prices.index[int(len(prices) * split)]
    ins = [r.loc[:cut] for r in trial_rets]
    best_i = int(np.argmax([x.mean() / x.std() if x.std() > 0 else -9 for x in ins]))
    best = combos[best_i]
    oos = trial_rets[best_i].loc[cut:]
    m_is = metrics(trial_rets[best_i].loc[:cut])
    m_oos = metrics(oos)
    m_bench_oos = metrics(bench_ret.loc[cut:])
    c3 = ("pass" if m_oos["sharpe"] >= 0.5 * max(m_is["sharpe"], 1e-9) and m_oos["cagr"] > 0
          else "warn" if m_oos["cagr"] > 0 else "fail")

    # 4. Benchmark
    p_beat = block_bootstrap_beat(real, bench_ret)
    c4 = "pass" if p_beat >= 0.8 else "warn" if p_beat >= 0.5 else "fail"

    # sample size flag
    n_tr = m_real.get("n_trades", 0)
    sample = "pass" if n_tr >= 100 else "warn" if n_tr >= 30 else "fail"

    checks = {"execution": c1, "luck": c2, "unseen": c3, "benchmark": c4, "sample": sample}
    fails = sum(v == "fail" for v in checks.values())
    warns = sum(v == "warn" for v in checks.values())
    verdict = "red" if fails >= 1 else "yellow" if warns >= 2 else "green"

    curve = lambda r: (1 + r).cumprod()
    step = max(1, len(prices) // 400)
    series = pd.DataFrame({"shown": curve(ideal), "realistic": curve(real),
                           "benchmark": curve(bench_ret)}).iloc[::step]

    return {
        "strategy": {"name": strategy.name, "description": strategy.description,
                     "ticker": strategy.ticker, "chosen": strategy.chosen,
                     "grid_size": len(combos), "claimed": strategy.claimed},
        "period": {"start": str(prices.index[0].date()), "end": str(prices.index[-1].date()),
                   "split": str(cut.date())},
        "cost_bps": cost_bps,
        "same_bar": m_same, "ideal": m_ideal, "realistic": m_real, "delayed": m_delayed,
        "benchmark": m_bench,
        "execution": {"shown_cagr": shown_cagr, "worst_realistic_cagr": worst, "cagr_kept": kept},
        "luck": ds,
        "unseen": {"best_on_early_years": best, "in_sample": m_is, "out_of_sample": m_oos,
                   "benchmark_out_of_sample": m_bench_oos},
        "benchmark_test": {"prob_beats_holding": p_beat},
        "checks": checks, "verdict": verdict,
        "series": {"dates": [str(d.date()) for d in series.index],
                   **{k: [round(float(v), 4) for v in series[k]] for k in series}},
    }


def save(result: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(result, f, indent=2, default=float)
