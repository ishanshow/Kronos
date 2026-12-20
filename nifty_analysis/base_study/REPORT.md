# Kronos-base on Nifty 50 — Walk-Forward Scenario & Time-Cycle Study

**Question:** In which market scenarios and time cycles does Kronos-base forecast Nifty 50 most accurately?

**Data:** Nifty 50 (`^NSEI`) daily history, 2007-09-17 to 2026-12-11 (4,719 bars), Yahoo Finance.
**Model:** `NeoQuasar/Kronos-base` (102.3M params, largest released Kronos checkpoint) + `Kronos-Tokenizer-base`.
**Sampling:** T=1.0, top_p=0.9, `sample_count=3`, seed 42, CPU.
**Forecasts:** 923 rolling-origin forecasts (570 daily, 242 weekly, 111 monthly). No lookahead: each origin uses only the preceding 256 bars (120 months for monthly bars).
**Evaluation:** MAPE, RMSE%, horizon-end direction hit, ±1%/±2% end-hit rates, signed bias, and a naive "carry last close" baseline.
**Regimes:** ex-ante at the forecast origin (200-bar/40-week/12-month SMA trend, trailing volatility, momentum z-score) plus ex-post window type.

> Important: forecast origins overlap, so the effective number of independent observations is much smaller than 923. Results describe this one index and period, not a universal law.

---

## 1. Headline result

Kronos-base has a **strong contrarian / mean-reversion bias** on Nifty. It is most accurate when the market is **range-bound (neutral trend), volatile, or coming off a down-move**, and least accurate in **persistent bull trends, up-momentum, and low-volatility drifts**.

- Overall daily forecasts: **median MAPE 4.65%**, mean 6.74%.
- It beat the naive last-close baseline in only **21.8%** of daily origins.
- Horizon-end direction hit rate: **47.9%**; day-over-day path direction: **49.6%**.
- It predicted an **up** move in only **29.6%** of forecasts, while the actual horizon return was positive **58.6%** of the time.
- Mean signed end error: **−2.9%**; median **−4.1%** (a persistent downward level bias).

This bias is the single most important finding. At a bull-market origin it predicted an up move only **0–4%** of the time; at a bear-market origin it predicted an up move **96–100%** of the time. It systematically fades trends.

![Directional bias](directional_bias.png)

---

## 2. Accuracy by time cycle

### 2.1 Daily bars, all history

| Horizon | n | Median MAPE | Mean MAPE | 90th pct | Naive median | Beat naive | End direction | End within ±2% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 week (5d) | 149 | **2.66%** | 4.09% | 7.12% | 1.14% | 20.1% | 45.6% | 24.8% |
| 2 weeks (10d) | 99 | 3.82% | 5.72% | 11.92% | 1.35% | 22.2% | 51.5% | 23.2% |
| 1 month (21d) | 149 | 5.12% | 7.27% | 13.26% | 2.15% | 22.1% | 48.3% | 15.4% |
| 2 months (42d) | 99 | 6.10% | 8.88% | 16.53% | 2.97% | 20.2% | 47.5% | 7.1% |
| 3 months (63d) | 74 | 6.96% | 9.54% | 17.09% | 3.62% | 25.7% | 47.3% | 5.4% |

Absolute error grows monotonically with the forecast horizon. The 1-week cycle is the most accurate in absolute terms, but even there the naive baseline has roughly half the median error.

![MAPE by horizon](mape_by_horizon.png)

### 2.2 Cross-cycle comparison on a common period (2017-09 onward)

Monthly bars need 120 months of history, so this comparison restricts all frequencies to the common 2017-09 to 2026 window.

| Timeframe | Horizon | n | Median MAPE | Naive median | Beat naive | End direction |
|---|---|---:|---:|---:|---:|---:|
| Daily | 1 week | 76 | **2.15%** | 1.02% | 22.4% | 52.6% |
| Daily | 2 weeks | 50 | 3.40% | 1.25% | 18.0% | 48.0% |
| Daily | 1 month | 76 | 4.53% | 1.84% | 19.7% | 47.4% |
| Daily | 2 months | 50 | 5.39% | 2.42% | 18.0% | 44.0% |
| Daily | 3 months | 37 | 5.05% | 3.80% | 27.0% | 51.4% |
| Weekly | 1 month | 61 | 6.17% | 2.12% | 16.4% | 39.3% |
| Weekly | 3 months | 59 | 9.94% | 3.17% | 11.9% | 42.4% |
| Weekly | 6 months | 35 | 13.86% | 4.37% | 14.3% | 31.4% |
| Monthly | 1 month | 37 | **3.60%** | 2.89% | **40.5%** | 51.4% |
| Monthly | 3 months | 36 | 5.57% | 4.34% | **41.7%** | **58.3%** |
| Monthly | 6 months | 35 | 7.30% | 6.32% | 28.6% | 40.0% |

![Cycle comparison](cycle_comparison.png)

**Cycle conclusions**

- **Daily bars: 1 week is the most accurate absolute cycle** (median 2.15–2.66%). Use daily bars for tactical horizons up to ~3 months.
- **Monthly bars are the best cycle for a 1-month horizon** (median 3.60% vs 4.53% daily) and the only cycle where the model beats the naive baseline in >40% of cases. Monthly 1-month forecasts also have the best ±2% hit rate (28.9%).
- **Weekly bars are the worst cycle at every horizon** (6.17% / 9.94% / 13.86% for 1/3/6 months). Do not resample Nifty to weekly bars for this model.
- For **3 months**, daily (5.05%) and monthly (5.57%) are close; weekly (9.94%) is far behind.
- For **6 months**, only monthly bars are usable (7.30%); weekly is 13.86%.

Why does weekly fail? The model's time features encode minute/hour/weekday/day/month but **not the elapsed time between bars**, and the published examples use daily and 5-minute K-lines. Weekly timestamps (always Friday) are likely out of distribution and trigger a strong bearish drift.

---

## 3. Best and worst scenarios

### 3.1 Trend regime at the forecast origin (daily)

| Horizon | Regime | n | Median MAPE | Mean MAPE | Beat naive | End direction | Predicted up | Actual up |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 week | Bear | 32 | 2.18% | 5.93% | 37.5% | 46.9% | 96.9% | 50.0% |
| 1 week | Neutral | 22 | **1.68%** | 2.06% | 31.8% | 50.0% | 36.4% | 50.0% |
| 1 week | Bull | 95 | 3.42% | 3.94% | 11.6% | 44.2% | 2.1% | 55.8% |
| 2 weeks | Bear | 20 | 4.31% | 9.66% | 20.0% | 55.0% | 100.0% | 55.0% |
| 2 weeks | Neutral | 17 | **1.21%** | 1.90% | **58.8%** | **70.6%** | 41.2% | 58.8% |
| 2 weeks | Bull | 62 | 4.96% | 5.49% | 12.9% | 45.2% | 0.0% | 54.8% |
| 1 month | Bear | 32 | 5.38% | 11.69% | 31.3% | 62.5% | 100.0% | 62.5% |
| 1 month | Neutral | 22 | **2.18%** | 3.23% | 40.9% | 54.5% | 77.3% | 50.0% |
| 1 month | Bull | 95 | 6.02% | 6.71% | 14.7% | 42.1% | 4.2% | 60.0% |
| 2 months | Bear | 20 | 6.19% | 14.18% | 20.0% | 55.0% | 100.0% | 55.0% |
| 2 months | Neutral | 17 | **2.43%** | 3.79% | **64.7%** | **76.5%** | 47.1% | 70.6% |
| 2 months | Bull | 62 | 7.70% | 8.56% | 8.1% | 37.1% | 0.0% | 62.9% |
| 3 months | Bear | 15 | 6.54% | 13.90% | 40.0% | **73.3%** | 100.0% | 73.3% |
| 3 months | Neutral | 12 | **2.88%** | 3.56% | **58.3%** | 58.3% | 41.7% | 66.7% |
| 3 months | Bull | 47 | 8.78% | 9.68% | 12.8% | 36.2% | 0.0% | 63.8% |

![Trend-regime heatmap](heatmap_trend.png)
![Direction heatmap](heatmap_direction.png)

**Neutral trend at origin is the clear sweet spot.** At 2–3 month horizons the model's median error is lower than naive, it beats naive on 58–65% of origins, and horizon direction is right 58–76% of the time. In bull regimes it is close to useless as a directional tool: it predicted an up move 0–4% of the time while the market rose 55–64% of the time, and direction accuracy fell to 36–44%.

### 3.2 Volatility regime at the origin (daily)

| Horizon | Low vol | Normal vol | High vol |
|---|---:|---:|---:|
| 1 week | 2.40% | 2.63% | 2.77% |
| 2 weeks | 3.92% | 4.07% | 3.37% |
| 1 month | 6.26% | 4.91% | 5.22% |
| 2 months | 6.63% | 7.09% | **4.20%** |
| 3 months | 9.78% | 6.90% | **4.66%** |

![Vol-regime heatmap](heatmap_vol.png)

High-volatility origins are **better** for 1–3 month forecasts: 3-month median MAPE 4.66%, direction 83.3%, and 50% beat rate. Low-volatility origins are the worst at 3 months (9.78%, 0% beat rate): the model fades a low-vol grind higher and gets run over.

### 3.3 Momentum regime at the origin (daily)

- **Down momentum at origin** is favorable at 1 month and 3 months: direction 68.6% and 70.6%, median MAPE 3.11% and 4.49%, beat rates 28.6% and 52.9%.
- **Up momentum at origin** is the worst: at 1–3 months, predicted-up frequency is 0–8%, direction 34–41%, beat rate 10–15%, median MAPE 6.4–9.3%.
- **Flat momentum** is intermediate and occasionally good (2-week median 2.08%, 3-month direction 52.6%).

### 3.4 Best and worst cells by median MAPE (trend × volatility, n≥15)

**Lowest median error**
| Cell | n | Median MAPE | Naive | Beat naive | Direction |
|---|---:|---:|---:|---:|---:|
| Daily 1w, neutral, normal vol | 16 | **1.80%** | 1.78% | 25.0% | 50.0% |
| Daily 1w, bear, high vol | 17 | 2.59% | 2.28% | 35.3% | 47.1% |
| Monthly 1m, bull, normal vol | 19 | 3.19% | 2.14% | 52.6% | 57.9% |
| Daily 1w, bull, low vol | 29 | 3.29% | 0.72% | 6.9% | 31.0% |
| Daily 1m, neutral, normal vol | 16 | 3.36% | 3.34% | 43.8% | 50.0% |
| Monthly 3m, bull, normal vol | 19 | 3.85% | 3.69% | 52.6% | 63.2% |

**Highest median error**
| Cell | n | Median MAPE | Naive | Beat naive | Direction |
|---|---:|---:|---:|---:|---:|
| Weekly 1m, bull, normal vol | 48 | 6.87% | 1.97% | 14.6% | 41.7% |
| Daily 2m, bull, normal vol | 41 | 8.39% | 2.43% | 4.9% | 34.1% |
| Daily 3m, bull, normal vol | 27 | 8.78% | 3.57% | 11.1% | 22.2% |
| Weekly 3m, bull, normal vol | 48 | 12.22% | 3.17% | 14.6% | 39.6% |
| Weekly 6m, bull, normal vol | 26 | 15.45% | 3.95% | 11.5% | 34.6% |

The pattern is consistent: **bull trend + normal volatility + longer horizon** is the failure mode, and weekly bars amplify it.

---

## 4. When did it work historically?

Median MAPE by forecast-origin year (daily bars):

- **1-month:** best in **2025 (2.75%), 2018 (2.93%), 2026 (3.13%), 2012 (3.54%)**; worst in **2008 (47.9%), 2009 (11.0%), 2021 (10.8%), 2014 (10.0%)**.
- **3-month:** best in **2022 (4.12%), 2025 (4.40%), 2013 (4.72%), 2026 (4.75%)**; worst in **2008 (57.9%), 2009 (16.5%), 2014 (15.3%), 2020 (14.6%)**.

![Yearly accuracy](yearly_mape.png)

The best years were **range-bound or mean-reverting** markets (2012, 2018, 2022, 2025–26). The worst were **crashes and strong trend years** (2008–09, 2014, 2020–21). 2008 dominates the error distribution: during the Lehman crash the model predicted a rally from 4,110 toward 4,880 while Nifty fell to 2,697.

---

## 5. Is it better than a random walk?

Mostly no.

![Model vs naive](model_vs_naive.png)
![Beat-naive rates](beat_naive.png)

- Daily overall: beats naive in **21.8%** of origins.
- Best daily horizon by beat rate: 3 months (25.7%); best daily cell: **2-month neutral trend (64.7%)** and **3-month neutral trend (58.3%)**.
- Monthly 1-month: 40.5% beat rate; monthly 3-month: 41.7%.
- Every other cycle/scenario is below 50%.
- Even when the model loses, it often loses by a lot: mean daily signed error is −2.9%, median −4.1% (it forecasts too low).

So the model is **not a replacement for a random-walk/level baseline** on Nifty. It adds value only as a **mean-reversion/direction signal in specific regimes**, not as a general point forecaster.

---

## 6. Practical conclusions

1. **Best absolute time cycle:** daily bars, 1 week (median 2.66% MAPE; 24.8% of ends within ±2%).
2. **Best cycle for a 1-month horizon:** monthly bars (median 3.60%; 28.9% within ±2%; 40.5% beat naive).
3. **Best 3-month setup:** daily bars in a neutral regime (median 2.88–5.05%; direction 51–58%).
4. **Avoid:** weekly bars at any horizon, and any long-horizon forecast in a bull/up-momentum/low-vol regime.
5. **Use it for direction, not price targets.** Day-over-day direction is a coin flip (49.6%); horizon-end direction is only useful in neutral/high-vol/down-momentum setups.
6. **Expect the model to fade strength.** In bull regimes it predicts down almost every time. If you use it mechanically in a trending market, it will be systematically wrong.
7. **The 2008/2020 lesson:** in a crash, the model buys the dip repeatedly. Crisis periods produce 40–60% MAPE. It needs a volatility/regime filter before any real use.

### Suggested operating rules from this study

- Use **daily 1-week** forecasts for tactical range signals.
- Use **monthly 1-month** forecasts for monthly planning, and **daily 2–3 month** forecasts only when price is near its long moving average (neutral regime).
- Treat high-volatility and post-selloff setups as the most promising for mean-reversion direction trades.
- Do **not** use weekly bars; if a longer horizon is needed, resample to monthly instead.
- Always compare against a naive baseline; on Nifty, beating "last close" is the real bar.

---

## 7. Caveats

- One index (Nifty 50) and one 18-year history; origins overlap heavily, so effective sample size is much smaller than 923.
- Monthly (35–38 per horizon) and some scenario cells (n≈15) are small; treat those conclusions as directional evidence, not statistical proof.
- Fixed hyperparameters (T=1.0, top_p=0.9, sample_count=3, 256-bar/120-month context). Different sampling settings, context lengths, or the small model may shift the numbers.
- No transaction costs, slippage, or portfolio construction; this measures forecast error, not strategy P&L.
- Regime labels are simple rules (SMA distance, trailing volatility, momentum z-score), not an exhaustive market taxonomy.
- The model was not fine-tuned on Nifty; fine-tuning is the most likely way to reduce the trend bias.

---

## 8. Files

| File | Contents |
|---|---|
| `forecasts.csv` | One row per forecast: all metrics and regime labels (923 rows) |
| `summary_by_horizon.csv` | Full-history accuracy by timeframe/horizon |
| `summary_common_period.csv` | 2017-09+ cross-cycle comparison |
| `summary_trend_regime.csv` | Accuracy by ex-ante trend regime |
| `summary_vol_regime.csv` | Accuracy by ex-ante volatility regime |
| `summary_momentum.csv` | Accuracy by momentum regime |
| `summary_window_regime.csv` | Accuracy by realized window type |
| `summary_window_vol.csv` | Accuracy by realized window volatility |
| `scenario_ranking.csv` | Trend × volatility cells ranked by median MAPE |
| `mape_by_horizon.png` | Model vs naive by daily horizon |
| `heatmap_trend.png` | Median MAPE by horizon × trend regime |
| `heatmap_vol.png` | Median MAPE by horizon × volatility regime |
| `heatmap_direction.png` | Horizon-end direction by horizon × trend regime |
| `cycle_comparison.png` | Daily vs weekly vs monthly on common period |
| `model_vs_naive.png` | Per-forecast model vs naive scatter |
| `beat_naive.png` | % of origins beating naive |
| `directional_bias.png` | Predicted vs actual up-rate by trend regime |
| `yearly_mape.png` | Median MAPE by origin year |
| `../../nifty_base_study.py` | Study runner |
| `../../nifty_study_report.py` | Summary/chart regeneration |

**Reproduce:**

```powershell
.\.venv\Scripts\python.exe nifty_base_study.py
.\.venv\Scripts\python.exe nifty_study_report.py
```
