# Kronos-base on Nifty 50
## Historical Analysis, Overlay Improvements, and a Data-Backed Strategy

**Report date:** 12 December 2026  
**Instrument:** Nifty 50 index (`^NSEI`), daily bars  
**Model:** `NeoQuasar/Kronos-base` (102.3M parameters) + `NeoQuasar/Kronos-Tokenizer-base`  
**Data window:** 17 Sep 2007 – 11 Dec 2026 (4,719 daily bars)  
**Forecast engine:** Kronos autoregressive path generation, T=1.0, top_p=0.9, `sample_count=3`, seed 42, CPU  
**Study size:** 923 walk-forward forecasts for the base study; 223 full-path forecasts for overlay testing

> **Scope note:** This is a research and forecast-error study, not investment advice. No transaction costs, slippage, taxes, or position sizing are included. All strategy suggestions are hypotheses supported by this historical sample and must be paper-traded and independently validated.

---

## Table of Contents

1. [Executive summary](#1-executive-summary)
2. [Data and methodology](#2-data-and-methodology)
3. [Base model performance](#3-base-model-performance)
4. [Diagnosis: why the raw model fails](#4-diagnosis-why-the-raw-model-fails)
5. [Improvements tested and their impact](#5-improvements-tested-and-their-impact)
6. [Recommended strategy](#6-recommended-strategy)
7. [Implementation blueprint](#7-implementation-blueprint)
8. [Risks, limitations, and what would change the conclusion](#8-risks-limitations-and-what-would-change-the-conclusion)
9. [Next steps](#9-next-steps)
10. [Appendices](#10-appendices)

---

## 1. Executive summary

### 1.1 What was tested

Kronos-base was evaluated on Nifty 50 with a strict walk-forward protocol. Each forecast saw only the preceding 256 daily bars and then recursively generated the next 5, 10, 21, 42, or 63 trading days. Weekly and monthly bars were tested as alternative "time cycles." Forecasts were compared with actual closes, a naive "last close" baseline, and a trailing-drift baseline.

A second study regenerated 223 full forecast paths for 1-month and 3-month horizons and tested five families of overlays:

1. rolling bias correction,
2. trend/momentum tilt,
3. indicator stacking with a ridge model,
4. blending with flat and drift baselines,
5. regime gating.

### 1.2 The five most important findings

1. **The raw model has a strong contrarian bias.** It predicted an up move in only **29.6%** of daily forecasts while Nifty's actual horizon return was positive **58.6%** of the time. In bull regimes it predicted up only **0–4%** of the time; in bear regimes it predicted up **96–100%** of the time. The median signed end error was **−4.1%**.

2. **Accuracy falls with horizon.** Daily median MAPE was **2.66%** at 1 week, **5.12%** at 1 month, and **6.96%** at 3 months. The model beat the naive last-close baseline in only **21.8%** of daily origins overall.

3. **The model works best in neutral, high-volatility, and post-selloff conditions.** In neutral-trend regimes at 2–3 month horizons it beat naive on **58–65%** of origins, with horizon direction correct **58–76%** of the time. In bull trends it was close to useless directionally.

4. **The biggest quality improvement is shrinkage, not more indicators.** Blending the model heavily with a trailing-drift baseline, and using the raw model only in neutral regimes, cut the out-of-sample 1-month median MAPE from **4.32% to 1.88%** and the 3-month MAPE from **5.04% to 3.42%**. Horizon direction improved from **47.9% to 61.6%** (1m) and **52.8% to 58.3%** (3m).

5. **Indicator stacking helps, but mostly for calibrated bands.** A ridge stack using India VIX, S&P 500, USD/INR, crude, Bank Nifty relative strength, RSI, ATR, volatility, and momentum reduced 1-month MAPE to **2.78%** and 3-month to **3.83%**, with near-zero bias. Its 3-month ±2% hit rate was **22.2%** vs **2.8%** raw and **8.3%** for the simple blend. It did not beat the simple blend on median error.

### 1.3 Recommended strategy in one paragraph

Use **daily bars and a 1-month horizon as the primary cycle**. In a neutral regime (price within ±2% of its 200-DMA), use the **raw Kronos path**. In a bull or bear regime, use **10% Kronos + 90% trailing-drift**. This "Regime-Gated Kronos-Drift 10/90" overlay produced a 1-month median path MAPE of **1.88%**, horizon direction of **61.6%**, and a ±2% hit rate of **38.4%** out of sample (2018–2026), improving on the raw model in **67.1%** of origins. For 3-month bands, the ridge stack is the better choice; for 3-month point direction, the gated blend is preferred. Avoid weekly bars entirely, and do not use the raw model's direction in low-volatility bull trends.

---

## 2. Data and methodology

### 2.1 Data

| Item | Detail |
|---|---|
| Instrument | Nifty 50 (`^NSEI`) |
| Source | Yahoo Finance |
| Daily history | 17 Sep 2007 – 11 Dec 2026, 4,719 bars |
| Weekly bars | 1,004 weeks (W-FRI) |
| Monthly bars | 232 months (month-end) |
| External data | India VIX (`^INDIAVIX`), S&P 500 (`^GSPC`), Bank Nifty (`^NSEBANK`), USD/INR (`INR=X`), crude (`CL=F`), US 10Y (`^TNX`), DXY (`DX-Y.NYB`) |

All external series were aligned to the Nifty trading calendar and forward-filled. Indicators at a forecast origin use only data available at that close.

### 2.2 Walk-forward protocol

- **Context:** 256 bars for daily and weekly models, 120 months for monthly models.
- **Origins:** rolling, with a stride chosen per horizon to balance sample size and overlap (daily 30–60 bars, weekly 8–13 bars, monthly 3 months).
- **No lookahead:** the future OHLCV is never visible to the model; indicators use only the history up to the origin close.
- **Recursive forecasts:** Kronos generates each path autoregressively. The study does not re-fit or peek at actuals inside the horizon.
- **Base study sample:** 923 forecasts — 570 daily, 242 weekly, 111 monthly.
- **Overlay study sample:** 223 full paths — 149 one-month and 74 three-month daily forecasts.

### 2.3 Regime definitions

All regime labels used for **scenario analysis** are ex-ante (known at the forecast origin):

| Regime | Rule |
|---|---|
| Trend | Bull if close > SMA200 × 1.02; bear if close < SMA200 × 0.98; else neutral. Weekly uses SMA40, monthly SMA12. |
| Volatility | High if 21-bar realized vol > 1.25 × its trailing 252-bar median; low if < 0.75 × median; else normal. |
| Momentum | Up if 63-bar return z-score > +0.5; down if < −0.5; else flat. |
| Window type (ex-post) | Horizon return z-score > +0.5 = up; < −0.5 = down; else flat. Used only for analysis, never as an input. |

### 2.4 Metrics

| Metric | Definition | Better |
|---|---|---|
| MAPE | Mean absolute percentage error across the forecast path | Lower |
| Median MAPE | Median across forecasts (robust to crisis outliers) | Lower |
| RMSE% | Root mean squared error divided by origin close | Lower |
| End direction | Whether predicted and actual end returns have the same sign | Higher |
| Path direction | Whether daily predicted and actual changes have the same sign | Higher |
| ±2% hit | Whether the end forecast is within ±2% of the actual end | Higher |
| Beat naive | Whether the forecast MAPE is lower than carrying the last close flat | Higher |
| Bias | Signed end error, (predicted end / actual end − 1) | Closer to 0 |

### 2.5 Development / evaluation split for overlays

Overlay parameters were selected on **2008–2017** and reported on **2018–2026**. The ridge stack is trained only on forecasts that precede the forecast being scored (expanding window), with a minimum of 80 prior forecasts.

This split matters: it prevents choosing the blend weight or trend-tilt strength on the same data used to claim improvement.

---

## 3. Base model performance

### 3.1 Daily horizons

| Horizon | n | Median MAPE | Mean MAPE | 90th pct | Naive median | Beat naive | End direction | ±2% hit | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 week (5d) | 149 | **2.66%** | 4.09% | 7.12% | 1.14% | 20.1% | 45.6% | 24.8% | −1.9% |
| 2 weeks (10d) | 99 | 3.82% | 5.72% | 11.92% | 1.35% | 22.2% | 51.5% | 23.2% | −2.0% |
| 1 month (21d) | 149 | 5.12% | 7.27% | 13.26% | 2.15% | 22.1% | 48.3% | 15.4% | −2.3% |
| 2 months (42d) | 99 | 6.10% | 8.88% | 16.53% | 2.97% | 20.2% | 47.5% | 7.1% | −4.2% |
| 3 months (63d) | 74 | 6.96% | 9.54% | 17.09% | 3.62% | 25.7% | 47.3% | 5.4% | −5.7% |

Overall daily: **570 forecasts, median MAPE 4.65%, beat naive 21.8%, end direction 47.9%, path direction 49.6%, predicted-up 29.6% vs actual-up 58.6%, mean signed end error −2.9%, median −4.1%.**

![Daily accuracy by horizon](base_study/mape_by_horizon.png)

### 3.2 Time cycles: daily vs weekly vs monthly

Monthly bars need 120 months of history, so this table uses the common 2017-09 to 2026 period for all frequencies.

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

**Cycle conclusions**

- **1 week daily** is the most accurate absolute cycle.
- **Monthly bars are the best cycle for a 1-month horizon** (3.60% vs 4.53% daily) and the only cycle with a >40% beat-naive rate.
- **Weekly bars are the worst cycle at every horizon.** The model's time features do not encode elapsed time, and weekly timestamps are likely out of distribution. Do not resample Nifty to weekly bars for Kronos.
- For 3 months, daily (5.05%) and monthly (5.57%) are close; for 6 months, monthly (7.30%) is far better than weekly (13.86%).

![Cycle comparison](base_study/cycle_comparison.png)

### 3.3 Trend regimes (daily)

| Horizon | Regime | n | Median MAPE | Mean MAPE | Beat naive | End direction | Pred. up | Actual up | Bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 week | Bear | 32 | 2.18% | 5.93% | 37.5% | 46.9% | 96.9% | 50.0% | +7.1% |
| 1 week | Neutral | 22 | **1.68%** | 2.06% | 31.8% | 50.0% | 36.4% | 50.0% | −0.2% |
| 1 week | Bull | 95 | 3.42% | 3.94% | 11.6% | 44.2% | 2.1% | 55.8% | −5.3% |
| 2 weeks | Bear | 20 | 4.31% | 9.66% | 20.0% | 55.0% | 100.0% | 55.0% | +12.7% |
| 2 weeks | Neutral | 17 | **1.21%** | 1.90% | **58.8%** | **70.6%** | 41.2% | 58.8% | −0.5% |
| 2 weeks | Bull | 62 | 4.96% | 5.49% | 12.9% | 45.2% | 0.0% | 54.8% | −7.1% |
| 1 month | Bear | 32 | 5.38% | 11.69% | 31.3% | 62.5% | 100.0% | 62.5% | +13.2% |
| 1 month | Neutral | 22 | **2.18%** | 3.23% | 40.9% | 54.5% | 77.3% | 50.0% | +1.2% |
| 1 month | Bull | 95 | 6.02% | 6.71% | 14.7% | 42.1% | 4.2% | 60.0% | −8.3% |
| 2 months | Bear | 20 | 6.19% | 14.18% | 20.0% | 55.0% | 100.0% | 55.0% | +13.1% |
| 2 months | Neutral | 17 | **2.43%** | 3.79% | **64.7%** | **76.5%** | 47.1% | 70.6% | −2.5% |
| 2 months | Bull | 62 | 7.70% | 8.56% | 8.1% | 37.1% | 0.0% | 62.9% | −10.2% |
| 3 months | Bear | 15 | 6.54% | 13.90% | 40.0% | **73.3%** | 100.0% | 73.3% | +7.2% |
| 3 months | Neutral | 12 | **2.88%** | 3.56% | **58.3%** | 58.3% | 41.7% | 66.7% | −2.4% |
| 3 months | Bull | 47 | 8.78% | 9.68% | 12.8% | 36.2% | 0.0% | 63.8% | −10.7% |

![Trend-regime heatmap](base_study/heatmap_trend.png)
![Direction heatmap](base_study/heatmap_direction.png)

**Neutral trend at origin is the clear sweet spot.** At 2–3 months the model's median error is lower than naive, it beats naive in 58–65% of origins, and horizon direction is right 58–76% of the time. Bull regimes are the failure mode: the model predicts down almost every time and is right only 36–44% of the time.

### 3.4 Volatility regimes (daily)

| Horizon | Low vol | Normal vol | High vol |
|---|---:|---:|---:|
| 1 week | 2.40% | 2.63% | 2.77% |
| 2 weeks | 3.92% | 4.07% | 3.37% |
| 1 month | 6.26% | 4.91% | 5.22% |
| 2 months | 6.63% | 7.09% | **4.20%** |
| 3 months | 9.78% | 6.90% | **4.66%** |

![Volatility-regime heatmap](base_study/heatmap_vol.png)

High-volatility origins are **better** for 1–3 month forecasts (3m: 4.66% median, 83.3% direction, 50% beat rate). Low-volatility origins are the worst at 3 months (9.78%, 0% beat rate): the model fades a low-vol grind higher and gets run over.

### 3.5 Momentum regimes (daily)

- **Down momentum at origin** is favorable at 1 month and 3 months: direction **68.6%** and **70.6%**, median MAPE 3.11% and 4.49%, beat rates 28.6% and 52.9%.
- **Up momentum at origin** is the worst: at 1–3 months predicted-up frequency is 0–8%, direction 34–41%, beat rate 10–15%, median MAPE 6.4–9.3%.
- **Flat momentum** is intermediate and occasionally good (2-week median 2.08%, 3-month direction 52.6%).

### 3.6 Best and worst cells (trend × volatility, n ≥ 15)

> These cells are ranked by **median error**, not by skill vs naive. A low-error cell can still lose to the naive baseline; check the "Beat naive" column.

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

### 3.7 Historical timing

Median MAPE by forecast-origin year (daily bars):

- **1 month:** best in **2025 (2.75%), 2018 (2.93%), 2026 (3.13%), 2012 (3.54%)**; worst in **2008 (47.9%), 2009 (11.0%), 2021 (10.8%), 2014 (10.0%)**.
- **3 months:** best in **2022 (4.12%), 2025 (4.40%), 2013 (4.72%), 2026 (4.75%)**; worst in **2008 (57.9%), 2009 (16.5%), 2014 (15.3%), 2020 (14.6%)**.

![Yearly accuracy](base_study/yearly_mape.png)

The best years were range-bound or mean-reverting (2012, 2018, 2022, 2025–26). The worst were crashes and strong trend years (2008–09, 2014, 2020–21). 2008 dominates the error distribution: during the Lehman crash the model predicted a rally from 4,110 toward 4,880 while Nifty fell to 2,697.

### 3.8 Is it better than a random walk?

Mostly no.

![Model vs naive](base_study/model_vs_naive.png)
![Beat-naive rates](base_study/beat_naive.png)

- Overall daily: beats naive in **21.8%** of origins.
- Best daily horizon by beat rate: 3 months (25.7%).
- Best daily cells: **2-month neutral (64.7%)** and **3-month neutral (58.3%)**.
- Monthly 1-month: 40.5% beat rate; monthly 3-month: 41.7%.
- Every other cycle/scenario is below 50%.
- Mean daily signed error is −2.9%, median −4.1%: the model forecasts too low.

---

## 4. Diagnosis: why the raw model fails

The problem is not random noise; it is a **systematic contrarian prior**.

![Directional bias](base_study/directional_bias.png)

| Condition at origin | Model predicts up | Actual up | Interpretation |
|---|---:|---:|---|
| Bear regime | 96.9–100% | 50–73% | Model expects a rebound |
| Neutral regime | 36.4–77.3% | 50–70% | Mixed, closest to reality |
| Bull regime | 0–4.2% | 54.8–63.8% | Model fades the trend almost every time |

This explains the whole error pattern:

- In **neutral/range-bound** markets, mean reversion is the right behavior, so the model works.
- In **high-volatility** markets, overshoots and rebounds are common, so the model often works.
- In **sustained bull trends**, the model is systematically short the trend, so it fails.
- In **bear markets**, it predicts rebounds; it gets direction right on bounces but produces huge level errors in crashes.
- Longer horizons compound the bias; weekly bars make it worse.

The model also has no explicit elapsed-time feature (only minute, hour, weekday, day, month), so it cannot distinguish a daily sequence from a weekly one by spacing. Its published examples are daily and 5-minute K-lines. Weekly Nifty bars are a domain shift.

---

## 5. Improvements tested and their impact

### 5.1 Overlay study setup

- **Paths:** 223 full paths regenerated for 1-month (149) and 3-month (74) daily forecasts.
- **Development:** origins before 2018 used to select parameters.
- **Evaluation:** origins from 2018 onward, untouched during selection.
- **Path correction:** adjustments are applied in log-return space with a linear ramp, so the end forecast receives the full correction while preserving the shape of the model path.
- **No lookahead:** bias corrections use only prior forecasts; the ridge stack trains only on prior forecasts.

### 5.2 Results by overlay family (out-of-sample 2018–2026)

| Overlay | 1m Median MAPE | 1m Direction | 1m ±2% hit | 3m Median MAPE | 3m Direction | 3m ±2% hit |
|---|---:|---:|---:|---:|---:|---:|
| Raw Kronos | 4.32% | 47.9% | 17.8% | 5.04% | 52.8% | 2.8% |
| Rolling bias correction | 2.98% | 47.9% | 13.7% | 5.74% | 58.3% | 8.3% |
| Trend tilt (alpha 1.5) | 3.01% | 45.2% | 19.2% | 5.03% | 44.4% | 8.3% |
| Indicator ridge stack | 2.78% | 49.3% | 34.3% | 3.83% | 55.6% | **22.2%** |
| 25% Kronos / 75% drift | 2.04% | 48.0% | 37.0% | 3.80% | 52.8% | 13.9% |
| **Gated 10% Kronos / 90% drift** | **1.88%** | **61.6%** | **38.4%** | **3.42%** | **58.3%** | 8.3% |
| Pure drift | 1.95% | 53.4% | 37.0% | 3.92% | 50.0% | 5.6% |
| Pure flat (last close) | 1.86% | n/a | 37.0% | 3.90% | n/a | 13.9% |

Notes:
- The flat baseline has no directional call; its direction is shown as n/a.
- The trend tilt and bias correction were selected on development data but still underperform the blend.
- The gated blend is the best combination of **low error and useful direction**.

### 5.3 The chosen overlay: gated 10/90

**Rules**

1. Compute the 200-DMA and the distance `trend_dist = close / SMA200 − 1`.
2. If `|trend_dist| ≤ 2%`, use the **raw Kronos path** (neutral gate).
3. Otherwise, compute `μ = mean daily log return over the trailing 252 sessions` and `drift_path(t) = last_close × exp(μ × t)`.
4. Final path = `0.10 × kronos_path + 0.90 × drift_path`.

**Impact vs raw model (2018–2026)**

| Metric | 1 month raw | 1 month gated | Impact | 3 months raw | 3 months gated | Impact |
|---|---:|---:|---:|---:|---:|---:|
| Median MAPE | 4.32% | **1.88%** | **−56%** | 5.04% | **3.42%** | **−32%** |
| Mean MAPE | 5.44% | **2.57%** | −53% | 7.43% | **4.39%** | −41% |
| End direction | 47.9% | **61.6%** | +13.7 pp | 52.8% | **58.3%** | +5.6 pp |
| ±2% hit | 17.8% | **38.4%** | +20.6 pp | 2.8% | 8.3% | +5.6 pp |
| Beat naive | 20.6% | **48.0%** | +27.4 pp | 27.8% | **52.8%** | +25.0 pp |
| Bias | −3.56% | **+0.23%** | near zero | −6.40% | **+0.14%** | near zero |
| Wins vs raw | — | **67.1%** | — | — | **63.9%** | — |

**By regime (1 month)**

| Regime | Raw MAPE | Gated MAPE | Raw direction | Gated direction | Raw ±2% | Gated ±2% |
|---|---:|---:|---:|---:|---:|---:|
| Bull | 4.87% | **1.58%** | 39.6% | **60.4%** | 8.3% | **39.6%** |
| Bear | 3.20% | **2.55%** | 80.0% | 80.0% | 26.7% | 26.7% |
| Neutral | 1.72% | 1.72% | 40.0% | 40.0% | 50.0% | 50.0% |

**By regime (3 months)**

| Regime | Raw MAPE | Gated MAPE | Raw direction | Gated direction | Raw ±2% | Gated ±2% |
|---|---:|---:|---:|---:|---:|---:|
| Bull | 7.35% | **3.29%** | 41.7% | **54.2%** | 0.0% | **12.5%** |
| Bear | 4.25% | 5.02% | 100% | 80% | 20.0% | 0.0% |
| Neutral | 2.65% | 2.65% | 57.1% | 57.1% | 0.0% | 0.0% |

The 3-month bear cell has only 5 forecasts; treat it as noise. The key result is robust across the much larger bull and neutral samples: **the overlay removes the trend-fade bias in bull markets without damaging the neutral sweet spot**.

### 5.4 Development vs evaluation consistency

| Period | Horizon | Raw median MAPE | Gated median MAPE | Raw direction | Gated direction |
|---|---|---:|---:|---:|---:|
| 2008–2017 | 1m | 6.39% | 2.72% | 48.7% | 48.7% |
| 2018–2026 | 1m | 4.32% | 1.88% | 47.9% | 61.6% |
| 2008–2017 | 3m | 8.69% | 3.71% | 42.1% | 63.2% |
| 2018–2026 | 3m | 5.04% | 3.42% | 52.8% | 58.3% |

The error reduction holds in both periods. The direction improvement is stronger in the evaluation period for 1 month and in development for 3 months, so treat the direction gain as encouraging but not fully stable.

### 5.5 Indicator stacking: features and coefficients

The ridge stack used:

- model predicted return,
- 200-DMA distance,
- 50/200-DMA ratio,
- 21-day and 63-day momentum z-scores,
- volatility ratio (21-day vs 252-day median),
- RSI(14), ATR%,
- India VIX percentile and 5-day change,
- S&P 500 21-day return,
- USD/INR 21-day return,
- crude 21-day return,
- Bank Nifty relative strength (21-day),
- horizon.

**Standardized ridge coefficients (in-sample interpretation only, 2018–2026):**

| Feature | Coefficient | Interpretation |
|---|---:|---|
| Model predicted return | +0.0148 | small positive weight; the model is heavily shrunk |
| VIX 5-day change | +0.0134 | rising VIX → higher forward return (bounce) |
| Horizon | +0.0132 | longer horizon → higher drift |
| 200-DMA distance | +0.0122 | trend-following tilt; corrects the model's fade |
| RSI | +0.0114 | momentum/trend tilt |
| Volatility ratio | +0.0098 | high vol → higher expected return |
| USD/INR 21-day return | −0.0094 | INR depreciation → lower Nifty return |
| 21-day momentum z | −0.0070 | short-term mean reversion |
| VIX percentile | −0.0063 | high VIX level → slightly lower return |
| Crude 21-day return | +0.0047 | mild positive |
| Bank Nifty relative strength | −0.0046 | mild contrarian |
| S&P 500 21-day return | +0.0029 | weak |
| ATR% | +0.0019 | weak |
| 50/200-DMA ratio | +0.0017 | weak |
| 63-day momentum z | −0.0004 | negligible |

The coefficients are small. The stack is mostly an intercept/drift model with indicator tilts, not a new alpha source. Use the signs as hypotheses; they are not causal.

### 5.6 What did not work

- **A fixed bias correction alone** removes the average bias but does not fix the path. It improved 3-month direction to 58.3% but left 1-month MAPE at 2.98% and worsened 3-month MAPE to 5.74%.
- **Trend tilt alone** (50/200-DMA + momentum + slope) improves the bias but still leaves large errors: 3.01% at 1 month, 5.03% at 3 months. It is a useful secondary correction, not a stand-alone fix.
- **Adding more indicators to the raw path** does not beat heavy shrinkage toward drift. The model's own path is the weak link.

---

## 6. Recommended strategy

### 6.1 Name and scope

**Strategy name:** Regime-Gated Kronos-Drift 10/90  
**Instrument:** Nifty 50 spot or liquid index proxy  
**Bar frequency:** Daily only  
**Primary horizon:** 1 month (21 trading days)  
**Secondary horizon:** 3 months (63 trading days), for planning/bands only  
**Direction:** Long/short signal, research stage  
**Data required:** Daily OHLCV, 200-DMA, 21-day realized volatility, trailing 252-day drift, optionally India VIX, USD/INR, S&P 500, Bank Nifty relative strength

### 6.2 Signal construction

At each close:

1. **Regime gate**
   ```
   sma200 = 200-day simple moving average of close
   trend_dist = close / sma200 - 1
   neutral = abs(trend_dist) <= 0.02
   ```
2. **Drift baseline**
   ```
   mu = mean of daily log returns over the last 252 sessions
   drift_path[t] = close * exp(mu * t), t = 1..h
   ```
3. **Kronos path**
   ```
   kronos_path = KronosPredictor.predict(...)   # h = 21 or 63
   ```
4. **Gated overlay**
   ```
   if neutral:
       final_path = kronos_path
   else:
       final_path = 0.10 * kronos_path + 0.90 * drift_path
   ```
5. **Signal**
   ```
   expected_return = final_path[-1] / close - 1
   direction = sign(expected_return)
   ```
6. **Optional confidence band (3-month)**
   Use the ridge stack's predicted end return and the historical residual quantiles. The stack's ±2% hit rate was 22.2% at 3 months, materially better than the simple blend (8.3%) and raw model (2.8%).

### 6.3 Decision table

| Regime at origin | 1-month action | 3-month action | Reason |
|---|---|---|---|
| **Neutral** (`|trend_dist| ≤ 2%`) | Use raw Kronos path; low error; direction only modest (40%) | Use raw Kronos path | Model's mean reversion works; 1.72%/2.65% median MAPE |
| **Bull** | Use gated 10/90; 1.58% MAPE, 60.4% direction, 39.6% ±2% | Use gated 10/90; 3.29% MAPE, 54.2% direction | Removes trend-fade bias |
| **Bear** | Use gated 10/90; 2.55% MAPE, 80% direction | Use gated with caution (5 observations; 5.02% MAPE) | Model catches rebounds but crashes produce tails |
| **High volatility** | Favor gated/raw mean-reversion setups; direction historically strong (61–83%) | Favor high-vol setups; base study 3m direction 83.3% | Mean reversion works in overshoots |
| **Low-vol bull** | Do **not** use raw model direction; use drift/flat | Avoid model direction | Worst cell; model fades a grind higher |
| **Up momentum** | Reduce model weight; prefer drift | Avoid raw model direction | Predicted-up 0–8%, direction 34–41% |
| **Down momentum** | Model can be useful (direction 68.6% at 1m) | Useful (direction 70.6% at 3m) | Mean-reversion rebound |

### 6.4 Expected performance (out-of-sample 2018–2026)

| Metric | 1 month | 3 months |
|---|---:|---:|
| Median path MAPE | **1.88%** | **3.42%** |
| Mean path MAPE | 2.57% | 4.39% |
| Horizon direction | **61.6%** | **58.3%** |
| ±2% hit rate | **38.4%** | 8.3% |
| Beat naive | 48.0% | **52.8%** |
| Win vs raw model | **67.1%** | **63.9%** |
| Bias | +0.23% | +0.14% |

### 6.5 Suggested use and sizing

These are data-informed suggestions, not investment advice:

1. **Use 1 month as the primary trading horizon.** Error is lower, ±2% hit rate is higher, and 61.6% direction is a usable edge. The 3-month model is better for planning and band-setting than for directional spot trades.
2. **Size by regime.**
   - Neutral: lower directional confidence (40%) → use for level planning or small tactical positions.
   - Bull/bear gated: direction 54–80% → modest directional risk.
   - High-vol: direction historically strong but tails are fat → use stops and smaller size.
3. **Always set a stop.** The ±2% hit rate is 38.4% at 1 month and 8.3% at 3 months (gated), so the forecast is not a precise target. Use a volatility-based stop (e.g., 1.5–2× ATR) and a time stop at the horizon.
4. **Do not trade the raw model's direction in a low-vol bull trend.** This is a consistently weak family of cells. The 3-month bull + normal-vol cell had 8.78% median MAPE, 36% direction, and a 12.8% beat rate; the 1-month bull + low-vol cell had 6.34% MAPE, 41.4% direction, and a 13.8% beat rate. The model fades the grind higher.
5. **Prefer the ridge stack for 3-month bands.** Its ±2% hit rate was 22.2% vs 8.3% for the gated blend, at the cost of a slightly higher median error (3.83% vs 3.42%).
6. **Treat the 6-month cycle as monthly-only.** Monthly bars: 7.30% median; weekly: 13.86%. There is no evidence for weekly bars.

### 6.6 Why this strategy is data-backed

- It is built on the two most robust patterns in the study: **the raw model's neutral-regime skill** and **its bull/bear contrarian bias**.
- The overlay's improvement holds in both development (2008–2017) and evaluation (2018–2026), and it wins against the raw model in 64–67% of origins.
- It does not rely on a single indicator or a black-box fit. The key inputs are transparent: 200-DMA distance, trailing drift, and the Kronos path.
- The optional ridge stack adds external indicators with a clear economic direction (VIX, USD/INR, S&P 500), but the simple version is preferred because it is more stable and easier to monitor.

### 6.7 What would make the strategy fail

- A regime it has not seen: a persistent low-volatility bull grind, a currency crisis, or a structural break in Nifty behavior.
- A change in the model's bias after fine-tuning or a model update.
- Heavy overlap in the evaluation windows; the effective sample is smaller than the headline count.
- A drift baseline that stops working if Nifty's long-term upward drift changes.
- Transaction costs and slippage, which are not modeled.

---

## 7. Implementation blueprint

### 7.1 Minimal production pipeline

```python
# 1. Data
df = load_daily_ohlcv("NIFTY")
df = add_indicators(df)          # SMA200, vol21, vol_ratio, RSI, ATR, momentum
ext = load_external_indicators() # VIX, SPX, USDINR, crude, BankNifty
df = align_external(df, ext)

# 2. Model
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-base")
predictor = KronosPredictor(model, tokenizer, max_context=512)

# 3. Forecast
h = 21 if horizon == "1m" else 63
hist = df.iloc[-256:]
kronos_path = predictor.predict(
    df=hist[["open","high","low","close","volume","amount"]],
    x_timestamp=hist.index.to_series(),
    y_timestamp=future_timestamps,
    pred_len=h, T=1.0, top_p=0.9, sample_count=3,
)["close"].to_numpy()

# 4. Overlay
trend_dist = df["close"].iloc[-1] / df["sma200"].iloc[-1] - 1
mu = np.log(df["close"]).diff().tail(252).mean()
drift_path = df["close"].iloc[-1] * np.exp(mu * np.arange(1, h + 1))

if abs(trend_dist) <= 0.02:
    final_path = kronos_path
else:
    final_path = 0.10 * kronos_path + 0.90 * drift_path

# 5. Signal
expected_return = final_path[-1] / df["close"].iloc[-1] - 1
signal = np.sign(expected_return)
```

### 7.2 Operational checklist

- [ ] Freeze the model version and tokenizer version.
- [ ] Log the forecast origin, context window, indicators, and path.
- [ ] Confirm no NaNs in OHLCV or indicators.
- [ ] Compute the 200-DMA and trailing drift on a clean adjusted series.
- [ ] Verify the neutral gate (`|trend_dist| ≤ 2%`) and record the regime.
- [ ] Store the raw Kronos path and the final path separately.
- [ ] Record the direction and expected return, plus the optional ridge band.
- [ ] Compare the realized path with both the raw model and the overlay.
- [ ] Update rolling metrics: median MAPE, direction hit, bias, win rate vs drift/naive.
- [ ] If the 20-forecast rolling median MAPE exceeds the historical 90th percentile, reduce risk or pause.

### 7.3 Monitoring dashboard

Track weekly:

| Metric | Target / alert |
|---|---|
| 20-forecast median MAPE (1m) | Alert if > 4% (historical eval 1.88%) |
| 20-forecast direction hit | Alert if < 50% |
| Signed bias | Alert if |bias| > 2% |
| Win rate vs drift | Alert if < 45% |
| Regime mix | Alert if bull/bear share exceeds historical range |
| Data freshness | Missing external data → fall back to simple gate |
| Model version | Log any change |

### 7.4 Retraining / recalibration

- **Drift baseline:** no training; recompute `mu` daily from the trailing 252 sessions.
- **Neutral threshold:** 2% was used in this study. Re-validate on rolling windows; do not tune on the evaluation period.
- **Ridge stack:** retrain monthly or quarterly on an expanding window; keep strong regularization (λ≈5) and a minimum of 80 prior forecasts.
- **Kronos:** fine-tune on Nifty data using `finetune_csv/` after collecting enough history; then re-run the full walk-forward study before deploying.

---

## 8. Risks, limitations, and what would change the conclusion

### 8.1 Statistical limitations

- **Overlapping windows:** The 923 base-study forecasts and 223 overlay forecasts overlap heavily. The effective independent sample is much smaller than the headline count.
- **Small evaluation samples:** The 3-month evaluation has 36 forecasts; the by-regime cells can have 5–24. The 3-month bear result (n=5) is especially fragile.
- **Single instrument, single history:** Nifty 50, 2007–2026. Results may not transfer to other indices, sectors, or time periods.
- **Parameter selection:** The neutral threshold (2%), blend weight (10%), and trend-tilt alpha were chosen on historical data. Even with a dev/eval split, multiple testing can overstate the edge.
- **No transaction costs:** No brokerage, slippage, taxes, or market impact. A 61.6% direction hit rate can disappear after costs if the edge is small.
- **Drift baseline strength:** Nifty has a long-term upward drift. Much of the improvement is shrinkage toward that drift, not new alpha. Beating a random-walk-with-drift baseline is harder than beating the raw model.

### 8.2 Model limitations

- Kronos was not fine-tuned on Nifty. Its contrarian bias is a learned prior, not a Nifty-specific insight.
- The model has no explicit elapsed-time feature; weekly bars are a domain shift.
- The mean of sampled paths is used; a median or quantile path may be more robust.
- The base model is the largest released checkpoint (`Kronos-large` is not public).

### 8.3 What would change the conclusion

- **Fine-tuning on Nifty** could remove the contrarian bias and make the raw model competitive, reducing the need for a 90% drift blend.
- **A different sampling scheme** (median of many paths, lower temperature) could change the error distribution.
- **A different regime definition** (e.g., 50/200 cross, ADX, VIX term structure) could improve the gate.
- **A structural change in Nifty** (lower drift, higher volatility, new market microstructure) could break the drift baseline.
- **Transaction costs** could erase the directional edge.

---

## 9. Next steps

1. **Fine-tune Kronos on Nifty daily data.** Use `finetune_csv/` with the 2007–2026 OHLCV. Fine-tune the tokenizer first, then the predictor. Re-run the same walk-forward protocol.
2. **Test a median-of-many-paths forecast.** Use `sample_count=10–20` and take the median path; compare with the mean. This may reduce outlier drift and improve the ridge stack.
3. **Add flow and breadth data.** FII/DII flows, advance-decline, sector breadth, and India VIX term structure are natural next features. They may improve the regime gate more than another price indicator.
4. **Build a proper strategy backtest.** Add entry/exit rules, transaction costs, position sizing, and risk limits. Measure Sharpe, drawdown, and turnover, not just MAPE.
5. **Paper-trade the gated blend for 3–6 months.** Track the monitoring dashboard before committing capital.
6. **Stress-test crisis windows.** Re-run on 2008, 2013 taper, 2020 COVID, and 2022. The overlay's bear-market behavior is the least understood part.

---

## 10. Appendices

### A. Metric definitions

- **MAPE** = mean(|predicted / actual − 1|) × 100 across the path.
- **Median MAPE** = median of forecast-level MAPE; robust to crisis outliers.
- **RMSE%** = sqrt(mean((predicted − actual)²)) / origin close × 100.
- **End direction** = sign(predicted end − origin close) equals sign(actual end − origin close).
- **Path direction** = mean(sign(daily predicted change) equals sign(daily actual change)) × 100.
- **±2% hit** = |predicted end / actual end − 1| ≤ 2%.
- **Beat naive** = forecast MAPE < MAPE of carrying the last close flat.
- **Bias** = mean(predicted end / actual end − 1) × 100.

### B. Base-study summary tables

Full tables:

- `base_study/summary_by_horizon.csv`
- `base_study/summary_common_period.csv`
- `base_study/summary_trend_regime.csv`
- `base_study/summary_vol_regime.csv`
- `base_study/summary_momentum.csv`
- `base_study/summary_window_regime.csv`
- `base_study/summary_window_vol.csv`
- `base_study/scenario_ranking.csv`

### C. Overlay-study tables

- `overlay/overlay_summary.csv`
- `overlay/overlay_forecasts.csv`
- `overlay/overlay_by_regime.csv`
- `overlay/paths.csv`
- `overlay/meta.csv`
- `overlay/external_features.csv`

### D. Figures

| Figure | File |
|---|---|
| Daily accuracy by horizon | `base_study/mape_by_horizon.png` |
| Trend-regime heatmap | `base_study/heatmap_trend.png` |
| Direction heatmap | `base_study/heatmap_direction.png` |
| Volatility heatmap | `base_study/heatmap_vol.png` |
| Cycle comparison | `base_study/cycle_comparison.png` |
| Model vs naive | `base_study/model_vs_naive.png` |
| Beat-naive rates | `base_study/beat_naive.png` |
| Directional bias | `base_study/directional_bias.png` |
| Yearly accuracy | `base_study/yearly_mape.png` |
| Overlay comparison | `overlay/overlay_variants.png` |
| Overlay examples | `overlay/overlay_examples.png` |

### E. Reproducibility

```powershell
# Base study (923 forecasts)
.\.venv\Scripts\python.exe nifty_base_study.py
.\.venv\Scripts\python.exe nifty_study_report.py

# Overlay paths (223 forecasts) and evaluation
.\.venv\Scripts\python.exe nifty_overlay_study.py
.\.venv\Scripts\python.exe nifty_overlay_analysis.py
```

### F. Glossary

- **Kronos:** An open-source foundation model for financial K-line data, trained on 45+ global exchanges.
- **K-line:** OHLCV candlestick bar.
- **Walk-forward:** A backtest that rolls the forecast origin forward, using only past data at each step.
- **Drift baseline:** A random walk with drift: `last_close × exp(μ × t)`.
- **Regime:** A market state (trend, volatility, momentum) defined by rules known at the forecast origin.
- **Neutral regime:** Price within ±2% of its 200-day moving average.
- **Gated overlay:** Apply a correction only in specified regimes.
- **Ridge stack:** A regularized linear meta-model that maps indicators and the model forecast to the actual return.

---

*End of report.*
