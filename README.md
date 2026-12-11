# Conviction homepage strategy audit

An independent backtest audit of the example strategy on [convictiontrade.ai](https://www.convictiontrade.ai): *"Chip stocks broke out and the news turned positive. Bought $500 of SMH."* The homepage shows a 2021–2026 backtest of **+38%**, a **61%** win rate and a **−9%** max drop.

**Interactive dashboard:** https://conviction-strategy-audit.netlify.app

Built by Spruha Nimkar as part of an application for Conviction's [Quantitative Engineer](https://www.ycombinator.com/companies/conviction/jobs/0HkAQMH-quantitative-engineer) role.

## What I found

| | Homepage | This audit |
|---|---|---|
| Total return, 2021–2026 | +38% | Holding SMH: **+302%**. Holding the S&P 500: +106% |
| Max drop | −9% | All 48 rebuilt versions: **−24% to −45%** |
| Win rate | 61% | Rebuilt versions: 30% to 60%, median 40% |
| Breakout plus a news filter that sees 20 days ahead | | **−9%** max drop, **64%** win rate |

The return is easy to reproduce: the median rebuilt version made about +40%. The drawdown is not. SMH fell 45% between December 2021 and October 2022, and no price-only version of the breakout sits out that fall. A news filter that already knows the next 20 days does, and it lands on almost exactly the homepage's drawdown and win rate. That's what happens when an AI scores 2022's headlines already knowing how 2022 ended.

This is a likely explanation, not a proven one. I can't see Conviction's real rules, the news filter here is simulated, and full foresight also pushes the return far past +38%.

## The checks

`audit.py` takes any strategy (a function from prices to daily positions, plus the grid of settings that were tried) and runs five checks:

| Check | Question | Method |
|---|---|---|
| Execution | How much of the shown result survives costs and a day's delay? | Next-bar fills, 5 bp per side, plus a two-bar delay |
| Luck | After counting every version tried, is the edge real? | Deflated Sharpe ratio (Bailey & López de Prado, 2014) |
| Unseen years | Does it hold up on data the settings weren't picked on? | 2021–2023 against 2024–2026 |
| Benchmark | Does it beat simply holding the market? | 800–2,000 block-bootstrap resamples, 20-day blocks |
| Sample size | Are there enough trades to trust the win rate? | Trade count |

Each check is pass, warn or fail. The verdict is red on any fail and yellow on two warnings. All 48 rebuilt versions come back red, because none beats holding SMH after adjusting for risk.

`leak.py` simulates a news filter that guesses SMH's next-20-day direction correctly 50% to 100% of the time (decided weekly, median of 25 random draws). Even 60% foresight cuts the max drop from −31% to −20%.

## Files

| File | What it does |
|---|---|
| `audit.py` | Backtest engine, metrics and the five checks |
| `strategies.py` | The rebuilt SMH breakout, its 48-version grid, and test strategies |
| `build_data.py` | Runs every version and writes `page_data.json` |
| `leak.py` | Look-ahead simulation, added to `page_data.json` |
| `build_page.py` | Fills `page_template.html` with the data and writes `site/index.html` |

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python build_data.py
.venv/bin/python leak.py
.venv/bin/python build_page.py
```

Prices are daily closes adjusted for splits and dividends, from Yahoo Finance through `yfinance`. Positions are decided at the close and filled at the next close.

## Contact

Spruha Nimkar · nimkarspruha17@gmail.com
