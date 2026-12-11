"""Partial look-ahead: a news filter that guesses SMH's next-20-day direction
correctly with probability `acc` (decided once per week). acc=0.5 knows nothing;
acc=1.0 knows the future. Median outcome over 25 random draws."""
import json
import numpy as np
from audit import load_prices, run_backtest, metrics, trades
from strategies import SMH_BREAKOUT as S

p = load_prices("SMH", "2021-01-01"); r = p["Close"].pct_change().fillna(0)
base = S.signal(p, S.chosen)
truth = (p["Close"].shift(-20) / p["Close"] - 1 > 0).astype(int)
week = p.index.to_period("W")
weekly = lambda s: ((1 + s).cumprod().resample("W-FRI").last() - 1)
out = {}
for acc in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    runs = []
    for seed in range(25):
        rng = np.random.default_rng(seed)
        wk = {w: rng.random() < acc for w in week.unique()}
        correct = np.array([wk[w] for w in week])
        guess = np.where(correct, truth.values, 1 - truth.values)
        filt = base * guess
        rr = run_backtest(p, filt, lag=1, cost_bps=5)
        m = metrics(rr, trades(filt, r))
        runs.append((m["total_return"], m, rr))
    runs.sort(key=lambda x: x[0]); ret, m, rr = runs[len(runs) // 2]
    out[str(acc)] = {"curve": [round(float(v), 4) for v in weekly(rr)], "ret": round(m["total_return"], 4),
                     "dd": round(m["max_drawdown"], 4), "win": round(m["win_rate"], 3), "trades": m["n_trades"]}
    print(acc, {k: out[str(acc)][k] for k in ("ret", "dd", "win", "trades")})
d = json.load(open("page_data.json")); d["leak"] = out
json.dump(d, open("page_data.json", "w"), separators=(",", ":"))
