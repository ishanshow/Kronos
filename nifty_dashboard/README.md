# Kronos · Nifty Intelligence Dashboard

A local, interactive research dashboard for Nifty 50 probabilistic outlooks, options/F&O positioning, breadth, macro, news sentiment, signal evidence, backtest/calibration and case studies.

![Dashboard preview](preview.png)

## Run

From the repository root:

```powershell
# install once if needed
.\.venv\Scripts\python.exe -m pip install Flask

# launch (data.json is already generated in nifty_dashboard/static)
.\.venv\Scripts\python.exe run_dashboard.py --port 5055
# open http://127.0.0.1:5055
```

Rebuild the dataset after refreshing underlying data/models:

```powershell
# refresh market/breadth/options/participant/flows caches
.\.venv\Scripts\python.exe nifty_v2_prepare.py

# optionally re-run walk-forward retest / case validation
.\.venv\Scripts\python.exe nifty_v2_backtest.py
.\.venv\Scripts\python.exe nifty_v2_case_validation.py

# rebuild dashboard JSON
.\.venv\Scripts\python.exe -m nifty_dashboard.build_data

# launch
.\.venv\Scripts\python.exe run_dashboard.py --port 5055 --rebuild
```

## Views

- **Overview** — horizon selector (5D, 1M, Dec-end, Jan-end, 3M), P(up) gauge, median target, 10–90% range, bear/base/bull scenarios, Nifty fan chart, market pulse, reliability snapshot, preview signals & headlines.
- **Probabilistic outlook** — full terminal return distribution, probabilities/tails, scenario table, quantile path table and fan chart.
- **Signals & evidence** — live reading + historical conditional forward-return states for 16 signals (trend, VIX, breadth, momentum, news, FPI flows, midcap RS, volatility, RSI, option PCR/skew/IV, FII positioning, futures basis), systematic strategy evidence and feature IC drivers.
- **Options & F&O** — PCR, ATM IV, IV skew/term structure, max pain, OI walls, futures basis/OI, participant-wise OI table and ratios, option-chain OI chart by strike and recent history charts.
- **Breadth & macro** — breadth gauges/cards, breadth history, macro & cross-asset cards, macro history selector, sector relative strength table.
- **News & events** — sentiment summary, daily sentiment trend, event-study table, event-tag frequency, searchable/filterable headlines.
- **Backtest & calibration** — sortable model performance table (dev/eval, 1M/3M), probability calibration cards/charts (Brier, pinball, interval coverage), conditional band coverage, November/December case studies, strategy evidence, coefficients/fine-tuning details.
- **Methodology & data** — validation protocol, data sources/coverage, reproducibility commands, full glossary with drill-down definitions.

## Interactions

- Click any metric card, signal card, info icon or glossary item to open the right-hand detail drawer with definition, interpretation, source, calculation and caveats.
- All charts have hover tooltips.
- Horizon segmented control updates the outlook, distribution and fan chart.
- Theme toggle (dark/light) persists locally; hash URLs (`#forecast`, `#derivatives`, `#backtest`, …) are linkable.
- **Refresh center (top-right refresh icon)**:
  - **Reload dashboard snapshot** — refetch current `data.json` instantly.
  - **Rebuild dashboard from local caches** — runs `build_data` server-side (~5–15s), no network or forecast rerun.
  - **Refetch live data + rerun forecasts** — refreshes Nifty/sector/macro/breadth, NSE option bhavcopy, participant OI, FPI/FII-DII flows, live RSS news; reruns 21d/30d/63d Kronos forecasts; rebuilds dashboard. Runs as a background job with live progress bar, job log, and auto-reload on completion (~1–3 min, needs internet + GPU/CPU inference). Source freshness table shows latest data date and cache update time for each dataset.
  - Freshness table uses **DD/MM/YYYY** dates with a **Days ago** column (calendar days from today) and colour markings: green **Fresh** (≤1 day), amber **Aging** (2–3 days), red **Stale** (≥4 days or behind latest Nifty data), grey **Missing**. Hover the days-ago badge for business-day age and lag vs Nifty.
  - **Per-source Refresh buttons**: every row in the freshness table has its own **↻ Refresh** button (Nifty prices, sectors, macro, breadth, options bhavcopy, participant OI, flows, news, and each of the 21d/30d/63d forecasts). Refreshing one source runs only that source's fetch/forecast job and then rebuilds the dashboard; all other sources are untouched and remain visible as stale/fresh. Forecast origins are tracked independently, and Nifty refresh warns when forecast sources now lag behind.
  - Background job survives closing the drawer; the top bar shows sync progress; page reload detects a running job from the server.
- **API endpoints**: `GET /api/data`, `GET /api/status`, `POST /api/jobs` (`{"mode":"rebuild"|"refetch"}` or `{"mode":"source","source":"macro"}`), `GET /api/jobs/current`, `GET /api/jobs/<id>`, `POST /api/refresh` (alias with optional `source`).
- Responsive layout for desktop and mobile.

## Notes

- Data are historical/EOD caches; forecasts are research outputs, not investment advice.
- The probabilistic distribution is deliberately conservative (25% model residual mixture + 75% unconditional historical base rates) because the models have only modest directional edge over a random-walk climatology; calibration metrics are shown openly.
