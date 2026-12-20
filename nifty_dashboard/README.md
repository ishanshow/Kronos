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

# V3: constituent data, Phase-3 alt data, stock aggregation features (fast, CPU/network)
.\.venv\Scripts\python.exe nifty_v3_prepare.py

# optional: batched stock-level Kronos history (top-15; ~20 min GPU), cases and 50-stock live (~1.5 min)
.\.venv\Scripts\python.exe nifty_v3_prepare.py --stock-history --stock-cases --stock-live

# V3 causal retest + report (nifty_analysis/improved/v3/V3_REPORT.md)
.\.venv\Scripts\python.exe nifty_v3_backtest.py

# V4: LLM-news scoring via OpenCode Go (cached/resumable) + strict-cutoff news backtest
.\.venv\Scripts\python.exe -m nifty_improve.llm_sentiment --mode score
.\.venv\Scripts\python.exe nifty_news_backtest.py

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
- **Constituents & stocks** — stock-level Kronos forecasts for all 50 current constituents: weighted/equal-weight predicted return, covariance-aware range, predicted breadth, dispersion, sector contribution bridge, per-stock weight/forecast/contribution table with search and click-through drawer. Point-in-time membership and free-float weights; raw Kronos bias caveats shown openly.
- **Breadth & macro** — breadth gauges/cards, breadth history, macro & cross-asset cards, macro history selector, sector relative strength table.
- **News & events** — lexicon + LLM sentiment summary, dual daily/5d sentiment trend, LLM score/confidence tags on headlines, horizon impact table (1D/5D/21D/63D rank IC + high−low tercile), causal 21D contrarian strategy table, V2 residual and 5D daily causal model ablation, **active factor impulse monitor** (live readings/changes + historical rank IC by horizon), event study and searchable headlines.
- **Backtest & calibration** — sortable model performance table (dev/eval, 1M/3M), probability calibration cards/charts (Brier, pinball, interval coverage), conditional band coverage, November/December case studies, strategy evidence, coefficients/fine-tuning details.
- **Methodology & data** — validation protocol, data sources/coverage, reproducibility commands, full glossary with drill-down definitions.

## Interactions

- Click any metric card, signal card, info icon or glossary item to open the right-hand detail drawer with definition, interpretation, source, calculation and caveats.
- All charts have hover tooltips.
- Horizon segmented control updates the outlook, distribution and fan chart.
- Theme toggle (dark/light) persists locally; hash URLs (`#forecast`, `#derivatives`, `#backtest`, …) are linkable.
- **Refresh center (top-right refresh icon)**:
  - **Reload dashboard snapshot** — refetch current `data.json` instantly.
  - **Rebuild dashboard from local caches** — runs `build_data` server-side (~15–30s), no network or forecast rerun.
  - **Refetch live data + rerun forecasts** — refreshes Nifty/sector/macro/breadth, NSE option bhavcopy, participant OI, FPI/FII-DII flows, live RSS news (including LLM scoring of new headlines), constituents, Phase-3 alt data; reruns stock-level and 21d/30d/63d Kronos forecasts; rebuilds dashboard. Runs as a background job with live progress bar, job log, and auto-reload on completion (~2–4 min, needs internet + GPU/CPU inference; LLM scoring needs OpenCode Go auth or `OPENCODE_GO_API_KEY`). Source freshness table shows latest data date and cache update time for each dataset.
  - Freshness table uses **DD/MM/YYYY** dates with a **Days ago** column (calendar days from today) and colour markings: green **Fresh** (≤1 day), amber **Aging** (2–3 days), red **Stale** (≥4 days or behind latest Nifty data), grey **Missing**. Hover the days-ago badge for business-day age and lag vs Nifty.
  - **Per-source Refresh buttons**: every row in the freshness table has its own **↻ Refresh** button (Nifty prices, sectors, macro, breadth, options bhavcopy, participant OI, flows, news, LLM news sentiment, Nifty 50 constituents OHLCV/weights, Phase-3 alt data, stock-level Kronos live forecasts, stock aggregation features, and each of the 21d/30d/63d forecasts). Refreshing one source runs only that source's fetch/forecast job and then rebuilds the dashboard; all other sources are untouched and remain visible as stale/fresh. Forecast origins are tracked independently, and Nifty refresh warns when forecast sources now lag behind. `news` also LLM-scores new live headlines; `llmnews` rescores any pending headlines.
  - Background job survives closing the drawer; the top bar shows sync progress; page reload detects a running job from the server.
- **API endpoints**: `GET /api/data`, `GET /api/status`, `POST /api/jobs` (`{"mode":"rebuild"|"refetch"}` or `{"mode":"source","source":"macro"}`; allowed sources include `nifty`, `sectors`, `macro`, `breadth`, `options`, `participant`, `flows`, `news`, `llmnews`, `stocks`, `alt`, `stockfc`, `stockagg`, `forecast21`, `forecast30`, `forecast63`), `GET /api/jobs/current`, `GET /api/jobs/<id>`, `POST /api/refresh` (alias with optional `source`).
- **V4 news/LLM research pipeline**: `nifty_improve/llm_sentiment.py` (20,526 headlines scored point-in-time with Claude Haiku 5.5 via OpenCode Go; local OpenCode service or `OPENCODE_GO_API_KEY`), `nifty_news_backtest.py` (strict retroactive-cutoff horizon IC, causal 21D contrarian strategy, V2 residual ablation, 5D daily causal ridge). Report: `nifty_analysis/improved/news_llm/NEWS_BACKTEST_REPORT.md`.
- **V3 research pipeline**: `nifty_improve/constituents.py` (point-in-time membership from index replacements, constituent OHLCV, free-float weights, constituent breadth), `nifty_improve/stock_forecasts.py` (batched Kronos history/cases/live), `nifty_improve/stock_aggregation.py` (weighted/equal/breadth/dispersion/sector/covariance features), `nifty_improve/alt_data.py` (global rates/risk, ETFs, stock F&O OI/basis, option gamma/skew/tails, news uncertainty), `nifty_v3_prepare.py`, `nifty_v3_backtest.py`. Results are stored in `nifty_analysis/improved/v3/V3_REPORT.md`; the V2 central model remains the headline forecast because V3 did not reliably beat it out-of-sample.
- Responsive layout for desktop and mobile.

## Notes

- Data are historical/EOD caches; forecasts are research outputs, not investment advice.
- The probabilistic distribution is deliberately conservative (25% model residual mixture + 75% unconditional historical base rates) because the models have only modest directional edge over a random-walk climatology; calibration metrics are shown openly.
- V3 experiment summary (2018-2026 eval, 73 1M / 36 3M origins): stock aggregation and Phase-3 features did **not** reliably improve the V2 headline model. Best new 1M stock variant `resid_stock_pure_d0.5` had 1.82% median MAPE vs 1.80% V2 hedge (but direction 63.0% vs 60.3%, ±2% hit 42.5% vs 39.7%); best new 3M stock variant `resid_stock_d1` had 2.91% median MAPE vs 2.84% V2 ensemble (but ±2% hit 19.4% vs 11.1%); causal BMA was worse (1.98% / 3.02%). Probabilistic score differences are within noise (1M Brier 0.236–0.239; 3M 0.217–0.227). The V2 model and 25/75 mixture remain the live forecast; V3 is retained for attribution (Constituents page) and shown openly in Backtest & calibration.
- V4 news/LLM summary: LLM sentiment is modestly better than the lexicon for 21-day contrarian/attention signal (21D rank IC -0.076 vs -0.048; causal 21D net Sharpe 0.35 vs -0.12, t~1.0) and flags relevance/confidence; however adding news to V2 residual models or 5D causal ridge models did not reliably improve forecast accuracy (no variant beats naive 5D MAE; V2 unchanged). LLM scoring is wired into live news refresh/headlines/dashboard; details in `nifty_analysis/improved/news_llm/NEWS_BACKTEST_REPORT.md`.
