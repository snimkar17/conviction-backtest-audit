"""Precompute everything the interactive page needs: every rebuilt version's
curve, metrics and checks, plus a look-ahead illustration."""

import json

import numpy as np
import pandas as pd

from audit import (block_bootstrap_beat, deflated_sharpe, load_prices, metrics,
                   run_backtest, trades)
from strategies import SMH_BREAKOUT as S

START, SPLIT, COST = "2021-01-01", "2023-12-20", 5.0

p = load_prices("SMH", START)
spy = load_prices("SPY", START)["Close"].reindex(p.index).ffill()
r = p["Close"].pct_change().fillna(0.0)
spy_r = spy.pct_change().fillna(0.0)
weekly = lambda s: (1 + s).cumprod().resample("W-FRI").last() - 1

combos = S.combos()
pos = [S.signal(p, c) for c in combos]
ideal = [run_backtest(p, x, lag=1) for x in pos]
real = [run_backtest(p, x, lag=1, cost_bps=COST) for x in pos]
late = [run_backtest(p, x, lag=2, cost_bps=COST) for x in pos]
trial_sr = [x.mean() / x.std() if x.std() > 0 else 0.0 for x in real]


def grade(v, good, ok):
    return "pass" if v >= good else "warn" if v >= ok else "fail"


versions = []
for i, c in enumerate(combos):
    m = metrics(real[i], trades(pos[i], r))
    mi, ml = metrics(ideal[i]), metrics(late[i])
    kept = min(m["cagr"], ml["cagr"]) / mi["cagr"] if mi["cagr"] > 0 else 0.0
    ds = deflated_sharpe(real[i], trial_sr)
    m_is, m_oos = metrics(real[i].loc[:SPLIT]), metrics(real[i].loc[SPLIT:])
    beat = block_bootstrap_beat(real[i], r, n=800)
    unseen = ("pass" if m_oos["sharpe"] >= 0.5 * max(m_is["sharpe"], 1e-9) and m_oos["cagr"] > 0
              else "warn" if m_oos["cagr"] > 0 else "fail")
    checks = {
        "execution": grade(kept, 0.7, 0.3),
        "luck": grade(ds["prob_real_deflated"], 0.95, 0.5),
        "unseen": unseen,
        "benchmark": grade(beat, 0.8, 0.5),
        "sample": grade(m["n_trades"], 100, 30),
    }
    fails = sum(v == "fail" for v in checks.values())
    warns = sum(v == "warn" for v in checks.values())
    versions.append({
        **c,
        "ret": round(m["total_return"], 4), "cagr": round(m["cagr"], 4),
        "dd": round(m["max_drawdown"], 4), "sharpe": round(m["sharpe"], 3),
        "win": round(m["win_rate"], 3), "trades": m["n_trades"],
        "cagr_ideal": round(mi["cagr"], 4), "cagr_real": round(m["cagr"], 4),
        "cagr_late": round(ml["cagr"], 4),
        "p_naive": round(float(ds["prob_real_ignoring_trials"]), 3),
        "p_real": round(float(ds["prob_real_deflated"]), 3),
        "sr_is": round(m_is["sharpe"], 2), "sr_oos": round(m_oos["sharpe"], 2),
        "beat": round(beat, 3),
        "checks": checks,
        "verdict": "red" if fails else "yellow" if warns >= 2 else "green",
        "curve": [round(float(v), 4) for v in weekly(real[i])],
    })
    print(i, c, versions[-1]["verdict"], checks)

# Look-ahead illustration: let a "news" filter see the next k trading days.
# Hold the breakout only when SMH's return over the next k days is positive.
base_i = combos.index(S.chosen)
fwd_curves = {}
for k in (0, 5, 10, 20):
    if k == 0:
        rr = real[base_i]
    else:
        fwd = p["Close"].shift(-k) / p["Close"] - 1
        filt = pos[base_i] * (fwd > 0).astype(float)
        rr = run_backtest(p, filt, lag=1, cost_bps=COST)
    m = metrics(rr, trades(filt if k else pos[base_i], r))
    fwd_curves[k] = {"curve": [round(float(v), 4) for v in weekly(rr)],
                     "ret": round(m["total_return"], 4), "dd": round(m["max_drawdown"], 4),
                     "win": round(m["win_rate"], 3)}
    print("lookahead", k, {x: fwd_curves[k][x] for x in ("ret", "dd", "win")})

w = weekly(r)
out = {
    "dates": [str(d.date()) for d in w.index],
    "smh": [round(float(v), 4) for v in w],
    "spy": [round(float(v), 4) for v in weekly(spy_r)],
    "versions": versions,
    "chosen": base_i,
    "lookahead": fwd_curves,
    "smh_stats": {k: round(v, 4) for k, v in metrics(r).items() if isinstance(v, float)},
    "spy_stats": {k: round(v, 4) for k, v in metrics(spy_r).items() if isinstance(v, float)},
    "end": str(p.index[-1].date()),
}
json.dump(out, open("page_data.json", "w"), separators=(",", ":"))
print("saved", len(json.dumps(out)) // 1024, "KB")
