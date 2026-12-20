# Kronos on Nifty 50 — Root Causes of Error and Data-Enriched Fixes

**Branch:** `feature/nifty-accuracy-improvements`  
**Fork:** `https://github.com/ishanshow/Kronos`  
**Scope:** research/forecast-accuracy study, not investment advice. No transaction costs or position sizing.

This report complements `nifty_analysis/KRONOS_NIFTY_COMPREHENSIVE_REPORT.md`.
It diagnoses why raw Kronos-base forecasts were inaccurate on Nifty 50 and
documents new data sources (Indian sector indices, macro assets, news
sentiment), model-inference changes and a causally validated ensemble.

---

## 1. Root causes of the inaccuracies

### 1.1 Dominant cause: a systematic contrarian prior in pretrained Kronos-base

From the original walk-forward study (570 daily forecasts):

| Symptom | Raw Kronos-base | Nifty 50 actual |
|---|---:|---:|
| Predicted an up move | **29.6%** | **58.6%** |
| Predicted up in bull regimes | **0–4.2%** | 54.8–63.8% |
| Predicted up in bear regimes | **96.9–100%** | 50–73% |
| Median signed end error | **−4.1%** | 0 |
| Beat naive last-close baseline | **21.8%** of origins | — |

The model is not making random errors; it fades sustained trends. In
neutral/range-bound regimes mean reversion is correct (3m neutral: 58–65% beat
naive), which is why the original overlay works when it gates the raw path.
In trending or low-volatility bull markets the prior is wrong almost every
time. This is the single largest driver of error and explains why raw MAPE
rises from 2.66% (1w) to 6.96% (3m) and why 2008/2014/2020–21 are the worst
years.

Likely origin: Kronos-base was pretrained on 45+ exchanges without Nifty
fine-tuning, and mostly on intraday/daily K-lines with different drift and
volatility structure. It has no India-specific objective or calibration.

### 1.2 Missing information in the forecast input

The raw Kronos forecast only sees Nifty OHLCV. The original overlay added a
small ridge stack afterwards, but:

- It used only **Bank Nifty 21-day relative strength**; **Nifty IT**, sector
  breadth/dispersion and short-term own/sector momentum were absent.
- It contained **no news or event information** (RBI policy, inflation, FII/DII
  flows, rupee, crude, global risk).
- Macro features used the **same calendar-date US close** (S&P 500, Nasdaq,
  DXY, US 10Y, gold, crude), which is not known at the Indian 15:30 IST close.
  This is a subtle lookahead in the original feature set.
- Sector indices themselves were never forecast, even though Bank Nifty and
  Nifty IT together drive a large share of Nifty moves.

### 1.3 Data-quality issue: zero volume and amount for 2007–2012

In `nifty_analysis/nifty50_2007_2026.csv`, **1,333 of 4,719 rows (28.3%) have
`volume == 0` and `amount == 0`** — every bar from 2007-09-17 until 2013-01-20.
The first non-zero Nifty volume is 2013-01-21. Sector indices have the same
problem: Bank Nifty and Nifty IT have zero volume for 2,472 / 2,486 rows (until
2011-05-31), and Auto/Metal/FMCG/Pharma/Energy/Realty are zero until 2010–2015.

Kronos expects a sixth-channel volume/amount signal. Feeding a constant-zero
channel for most of the 2008–2017 development period is an out-of-distribution
input and distorts the tokenizer's volume tokens. We built a traded-volume
proxy (NIFTYBEES.NS ETF volume from 2009, extended back to 2007 with a basket
of 10 Nifty heavyweights, scaled to Nifty volume) and repaired all indices.

**Honest effect size:** on a 17-origin pilot across 2008–2026, repairing volume
changed median MAPE only 5.70% → 5.75% and mean MAPE 7.80% → 7.62%. So zero
volume is a real data defect worth fixing, but it is **not** the primary cause
of the contrarian bias. The full 223-origin run with volume repair + median of
5 samples changed eval raw median MAPE 4.32% → 4.16% (1m) and 5.04% → 5.01%
(3m) — a small improvement, not a fix for the directional prior.

### 1.4 Inference/sampling issues

- The original study averaged **3 stochastic paths** (`sample_count=3`, T=1.0)
  in normalized space. Path variance is high, and the mean of three paths is a
  noisy estimator.
- On the pilot, median-of-samples at T=1.0 was similar to mean (5.82% vs
  5.75% median MAPE), while lowering temperature to **T=0.7** improved pilot
  median MAPE from 5.83% to 5.20%. This was re-tested on the full one-month
  evaluation set (see results).
- Trying a **512-bar context** (more history) made things much worse in the
  pilot: median MAPE 5.70% → 6.64% and mean bias −0.24% → −8.91%. Because
  Kronos normalizes each forecast window by its own mean/std, a longer window
  spans more trend and amplifies the contrarian prior. The original 256-bar
  convention is better and is kept.
- **Sample-path 10–90% bands are badly overconfident**: on the 223-origin
  study, the end-of-horizon 10–90% band from 5 sampled paths covered only
  ~10% (1m) and ~6% (3m) of realized ends, far below the nominal 80%. Sample
  paths measure stochastic decoding noise, not real market uncertainty; bands
  must be calibrated from realized historical residuals.

### 1.5 Time representation and fine-tuning

Kronos's time features are only `minute, hour, weekday, day, month`; there is
no elapsed-time or "days since previous bar" feature. Daily bars are a
different granularity from the model's intraday pretraining, and weekly bars
are a pure domain shift (which is why weekly was the worst cycle in the
original study). The model was never fine-tuned on Nifty daily data.

### 1.6 Evaluation-methodology problems

- **Overlapping windows**: the 923 base forecasts and 223 overlay forecasts
  overlap heavily; the effective independent sample is much smaller. 3-month
  evaluation has only 36 forecasts and some regime cells have n=5.
- **Lookahead bias in the original ridge stack**: the original loop trains on
  `meta.iloc[:i]` after sorting by `(origin_date, horizon)`. This includes
  forecasts whose outcome had not happened yet at the current origin, and for
  a 63-day forecast it includes the *same-origin* 21-day forecast's realized
  outcome (which occurs 21 days in the future). The new `causal_walk_forward_ridge`
  only trains on forecasts with `end_date <= origin_date`. Results below show
  the difference.
- **Parameters tuned on a small development set** (neutral ±2% gate, 10/90
  blend, trend alpha), then reported on a small evaluation set; multiple
  testing can overstate the edge.
- A flat last-close baseline already has 1.86% 1m median MAPE; much of the
  apparent improvement is shrinkage toward drift/flat, not new alpha.

### 1.7 News/event blindness

Crises (2008 Lehman, 2020 COVID, 2022 rate shock) dominate the error tail. The
model has no news input, no volatility-event awareness and no sector-flow
information. We built a 20,205-headline historical dataset (2012–2026) and a
live news pipeline to measure and incorporate this information.

---

## 2. What was built

### 2.1 Data layer (`nifty_improve/data.py`)

- Repaired Nifty volume/amount via ETF + heavyweight-basket volume proxy.
- Downloaded and cached daily OHLCV for 8 Indian sector indices:
  Bank Nifty (`^NSEBANK`), Nifty IT (`^CNXIT`), Auto, FMCG, Pharma, Metal,
  Realty, Energy — all with repaired volume.
- Downloaded 8 macro/global series: India VIX, S&P 500, Nasdaq, USD/INR,
  crude, gold, US 10Y yield, DXY.

### 2.2 News pipeline (`nifty_improve/news.py`)

- Historical headlines from Google News RSS using monthly `after:`/`before:`
  queries (2012-01 to 2026-12, **20,205 scored headlines**; market query plus
  sector/RBI/FII query from 2017). Cached per month.
- Live headlines from Google News RSS plus direct RSS feeds from Economic
  Times, Moneycontrol, Business Standard, LiveMint and The Hindu BusinessLine.
- Transparent finance lexicon (~180 terms), negation/intensifier handling,
  India-specific phrase patterns (RBI rate cut/hike, FII/DII buying/selling,
  rupee, crude, inflation, earnings, global risk, policy, legal risk) and
  event tags. ~19% positive, ~15% negative, ~66% neutral headlines.
- Daily features: sentiment mean/3d/5d/21d, sentiment change, attention shock
  (`news_count_rel`), pos/neg ratio, net hits and event rates. Features are
  lagged by one trading day in backtests to avoid after-close leakage.
- Impact analysis (`news_impact.csv`): lag-1 news sentiment has a small but
  consistent **contrarian** relationship with forward Nifty returns:
  5-day sentiment vs 63-day forward return: Pearson IC −0.055, rank IC −0.044,
  high-minus-low tercile −0.79%; vs 21-day return: rank IC −0.034. FII-selling
  events and positive-sentiment-ratio days also show negative forward rank IC
  (-0.04 to -0.05). This is a modest risk/fade signal, not a standalone alpha.

### 2.3 Feature layer (`nifty_improve/features.py`)

10 technical features, 16 macro features (US/global series lagged one trading
day; added 5-day and 1-day changes), 10 sector features (Bank/IT/Auto/Metal/FMCG
relative strength and momentum, sector breadth above 21-day/50-DMA, sector
dispersion), and 14 news/event features. All aligned to Nifty trading days.

### 2.4 Model/inference changes (`model/kronos.py`, `nifty_improve/modeling.py`)

- Backward-compatible `sample_aggregate` (`mean` default / `median`) and
  `return_samples` options added to `KronosPredictor.predict`.
- `KronosForecaster` wrapper producing median paths and sampled quantile bands.
- Causal walk-forward ridge stack, regime-gated drift overlays, ramp/end-path
  transforms.
- Cached improved forecasts for the same 223 origins used by the original
  overlay study: Nifty median-of-5 with bands, Bank Nifty and Nifty IT
  median-of-3, plus a T=0.7 one-month variant.
- Fine-tuning configuration for Nifty daily bars (train 2007–2015, validation
  2016–2017, test 2018–2026; frozen tokenizer) in
  `finetune_csv/configs/config_nifty50_daily.yaml`.

---

## 3. Validation protocol

- Same 223 walk-forward origins as the original overlay study (149 one-month /
  74 three-month daily forecasts), daily bars only.
- Parameters/feature sets are compared on development origins **before 2018**
  and reported on evaluation origins **2018–2026**.
- Ridge models train only on forecasts with `end_date <= origin_date`
  (strictly realized), with expanding windows and minimum 80 prior forecasts.
- News features at origin D use only news up to D-1; US/global macro features
  are shifted one trading day to match the Indian close.

---

## 4. Results

### 4.1 Raw Kronos changes (same 223 origins)

| Horizon | Period | Variant | Median MAPE | Mean MAPE | End dir | ±2% hit | Bias |
|---|---|---|---:|---:|---:|---:|---:|
| 1m | eval | original raw (s3, T=1.0, mean) | 4.32% | 5.44% | 47.9% | 17.8% | −3.56% |
| 1m | eval | volume-repaired, median-5 | 4.16% | 5.65% | 48.0% | 15.1% | −3.96% |
| 1m | eval | volume-repaired, median-3, T=0.7 | 4.17% | 5.43% | 46.6% | 17.8% | −3.21% |
| 3m | eval | original raw (s3, T=1.0, mean) | 5.04% | 7.43% | 52.8% | 2.8% | −6.40% |
| 3m | eval | volume-repaired, median-5 | 5.01% | 7.59% | 47.2% | 8.3% | −6.84% |
| 1m | dev | original raw | 6.39% | 9.02% | 48.7% | 13.2% | −1.10% |
| 1m | dev | volume-repaired, median-5 | 5.95% | 7.71% | 52.6% | 11.8% | −2.35% |
| 3m | dev | original raw | 8.69% | 11.55% | 42.1% | 7.9% | −5.09% |
| 3m | dev | volume-repaired, median-5 | 8.45% | 10.81% | 44.7% | 13.2% | −5.45% |

**Takeaway:** these inference/data fixes are modest. Volume repair improves
mean error; lower temperature reduces negative bias; median-of-samples and
512 context do not solve the contrarian prior. The overlay/ensemble remains
essential.

### 4.2 Regime-gated overlay and enriched ensembles — evaluation 2018–2026

One-month horizon (n=73)

| Variant | Median MAPE | Mean MAPE | End dir | ±2% hit | Beat naive | Bias |
|---|---:|---:|---:|---:|---:|---:|
| Flat (last close) | 1.86% | 2.54% | n/a | 37.0% | 9.6% | −0.49% |
| **Gated 10/90 (original raw, recommended 1m)** | **1.88%** | **2.57%** | **61.6%** | **38.4%** | **48.0%** | **+0.23%** |
| Drift only | 1.95% | 2.67% | 53.4% | 37.0% | 35.6% | +0.61% |
| Gated 10/90 (new median path) | 1.96% | 2.58% | 61.6% | 38.4% | 50.7% | +0.19% |
| Ridge (legacy features, causal) | 2.97% | 3.53% | 46.6% | 32.9% | 30.1% | +0.24% |
| Ridge tech+macro+sector-pred end-path | 2.25% | 3.24% | 43.8% | 31.5% | 34.3% | −0.06% |
| Ridge tech+macro end-path | 2.39% | 3.06% | 53.4% | 31.5% | 39.7% | +0.06% |
| Ridge + news end-path | 2.34% | 3.26% | 42.5% | 30.1% | 37.0% | +0.04% |
| Ridge full (tech+macro+sector+news) end-path | 2.53% | 3.54% | 43.8% | 21.9% | 32.9% | −0.16% |
| Residual stack (tech+macro+sector-pred) on gated | 2.13% | 2.72% | 52.1% | 34.3% | 39.7% | +0.06% |
| Hybrid gated + full-ridge (50/50) | 2.20% | 2.81% | 46.6% | 34.3% | 43.8% | −0.03% |
| Raw Kronos original | 4.32% | 5.44% | 47.9% | 17.8% | 20.6% | −3.56% |

Three-month horizon (n=36)

| Variant | Median MAPE | Mean MAPE | End dir | ±2% hit | Beat naive | Bias |
|---|---:|---:|---:|---:|---:|---:|
| **Residual stack (tech+macro+sector-pred, damped 0.5)** | **3.08%** | **4.28%** | **58.3%** | **11.1%** | **52.8%** | **+0.15%** |
| Residual stack + news (damped 1.0) | **3.05%** | 4.40% | 55.6% | **25.0%** | 47.2% | +0.47% |
| **Hybrid old-gated + full-ridge (50/50)** | **3.40%** | 4.41% | **63.9%** | **25.0%** | 47.2% | −0.05% |
| Gated 10/90 (original raw) | 3.42% | 4.39% | 58.3% | 8.3% | 52.8% | +0.14% |
| Gated 10/90 (new median path) | 3.42% | 4.41% | 52.8% | 8.3% | 50.0% | +0.14% |
| Ridge tech+macro end-path | 3.44% | 4.46% | 52.8% | 22.2% | 38.9% | +0.16% |
| Hybrid gated(new) + full-ridge | 3.46% | 4.45% | 61.1% | 25.0% | 47.2% | −0.05% |
| Flat (last close) | 3.90% | 4.32% | n/a | 13.9% | 2.8% | −2.29% |
| Drift only | 3.92% | 4.93% | 50.0% | 5.6% | 36.1% | +1.35% |
| Ridge full end-path | 4.10% | 5.16% | 52.8% | 13.9% | 30.6% | −0.10% |
| Raw Kronos original | 5.04% | 7.43% | 52.8% | 2.8% | 27.8% | −6.40% |

**What the results say**

- **1-month:** the simple gated 10/90 overlay is still the best point
  forecast (1.88% median MAPE, 61.6% direction, 38.4% ±2% hit). Enriched
  features do not beat it at 1m; adding 56 features to a small ridge stack
  overfits (full ridge 2.53% vs tech+macro 2.39% vs legacy 2.97%).
- **3-month:** the enriched models do add value.
  - The **damped residual stack** using technical + macro + Bank/IT forecast
    features cuts median MAPE from 3.42% to **3.08%** while preserving
    direction (58.3%), beat-naive (52.8%) and near-zero bias. On the 17
    comparable development forecasts it also improved median MAPE (2.83% vs
    3.12%) while keeping direction. This is the most robust 3m accuracy gain.
  - The **hybrid old-gated + full-ridge** improves direction to **63.9%**
    (+5.6 pp) and ±2% hit rate to **25%** (+16.7 pp) at slightly lower MAPE
    (3.40%). Caveat: on the 11 comparable development forecasts it was worse
    than gated (2.54% vs 2.28%, direction 55% vs 73%), so treat the direction
    gain as promising but not fully validated.
  - Adding **news** to the 3m residual stack improves ±2% hit rate to **25%**
    and median MAPE to **3.05%**, but slightly lowers direction/beat-naive;
    use news as a fade/risk feature rather than a standalone predictor.
- **Sector predictions** (Kronos on Bank Nifty / Nifty IT) are noisy and
  inherit the same downward bias: on evaluation origins Bank Nifty median
  path MAPE is 4.97% (1m) / 6.60% (3m) with 53% direction; Nifty IT is 9.18%
  (1m) / 12.11% (3m) with 47–49% direction. They help slightly as ridge
  features (sector-pred ridge beats tech+macro at 1m MAPE 2.25% vs 2.39%),
  and sector breadth/momentum features are useful, but raw sector forecasts
  should not be traded standalone without the same drift/gating overlay.

### 4.3 Causal-stack check (lookahead diagnosis)

On this sample the legacy ridge's lookahead changed headline error only
slightly (1m median MAPE 2.97% lookahead vs 2.97% causal; 3m 3.87% vs 3.90%,
direction 55.6% both), so the original ridge result was not mainly an artifact.
Still, including forecasts that have not yet ended is a methodological bug;
the new implementation enforces `end_date <= origin_date`.

### 4.4 Confidence bands: sampled vs empirically calibrated

Nominal 10–90% band should cover 80% of realized ends:

| Period / horizon | Sample band end-cover | Sample band path-cover | Calibrated end-cover | Calibrated path-cover | Calibrated end width |
|---|---:|---:|---:|---:|---:|
| Eval 1m | 9.6% | 12.5% | **86.3%** | 64.5% | 25.1% |
| Eval 3m | 5.6% | 10.2% | **78.8%** | 54.6% | 34.3% |
| Dev 1m | 10.5% | 13.5% | 88.9% | 64.4% | 30.9% |

Kronos sample paths are far too narrow. Scaling the path by strictly prior
realized end-error quantiles fixes the end-of-horizon coverage. The live
script reports both bands.

### 4.5 News impact evidence

20,205 scored headlines (2012–2026). Lag-1 feature vs forward Nifty returns:

| Horizon | Feature | Pearson IC | Rank IC | High−low tercile return |
|---:|---|---:|---:|---:|
| 63d | news_sent_5d | −0.055 | −0.044 | −0.79% |
| 21d | news_sent_3d | −0.048 | −0.035 | −0.42% |
| 21d | news_sent_5d | −0.050 | −0.034 | −0.55% |
| 63d | ev_fii_sell | −0.033 | −0.052 | n/a |
| 63d | news_pos_ratio | −0.043 | −0.040 | n/a |

Sentiment quintiles (21-day forward return; baseline 0.91%): most-positive
quintile **0.41%**, second-highest **1.22%**, most-negative **1.13%**. At
63 days: most-positive **1.47%** vs baseline **2.56%**. Event days: RBI rate
cut 21d +0.36% vs baseline +0.91%; FII-selling +0.62%; global-risk +1.28%;
rate-hike +1.92% (small n). Strong positive news flow is a contrarian fade
signal at 1–3 months; news is modest but consistent, and not a daily timing
tool.

### 4.6 Fine-tuning (Nifty daily predictor)

Fine-tuned the Kronos-base predictor for 2 epochs (4.8 min on RTX 4060;
frozen released tokenizer) on volume-repaired Nifty daily bars with a strict
chronological split: train 2007-2015 (1,704 windows), validation 2016-2017,
out-of-sample evaluation 2018-2026 (the same 109 eval origins).  Training
loss fell 2.77 -> 2.53; validation loss 2.66 -> 2.65.  Config and data:
`finetune_csv/configs/config_nifty50_daily.yaml`,
`finetune_csv/data/nifty50_daily_2007_2026.csv`.

| Variant | Horizon | Median MAPE | Mean MAPE | End dir | ±2% hit | Beat naive | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original raw | 1m | 4.32% | 5.44% | 47.9% | 17.8% | 20.5% | −3.56% |
| **Fine-tuned raw** | 1m | **2.52%** | **3.28%** | 38.4% | 21.9% | 27.4% | **−2.20%** |
| Original gated 10/90 | 1m | 1.88% | 2.57% | 61.6% | 38.4% | 48.0% | +0.23% |
| Fine-tuned gated 10/90 | 1m | 1.92% | 2.67% | 53.4% | 34.3% | 45.2% | +0.37% |
| Original raw | 3m | 5.04% | 7.43% | 52.8% | 2.8% | 27.8% | −6.40% |
| Fine-tuned raw | 3m | 5.61% | 6.30% | 47.2% | 5.6% | 22.2% | −8.00% |
| Original gated 10/90 | 3m | 3.42% | 4.39% | 58.3% | 8.3% | 52.8% | +0.14% |
| Fine-tuned gated 10/90 | 3m | 4.25% | 4.71% | 58.3% | 8.3% | 44.4% | +0.03% |

**Takeaway:** fine-tuning substantially reduces the raw model's level error
and negative bias at 1 month (median MAPE 4.32% -> 2.52%) but degrades
direction (47.9% -> 38.4%) and hurts 3-month and neutral-regime behavior; the
fine-tuned gated overlay does **not** beat the original gated overlay
(1.92% vs 1.88% at 1m, 4.25% vs 3.42% at 3m). Two epochs / 1,704 samples are
a small adaptation; longer fine-tuning, learning-rate tuning, and possibly
fine-tuning the tokenizer or using a larger/multi-index dataset could help,
but it is not a drop-in replacement yet. Results saved in
`finetune_eval_summary.csv` and `finetune_eval_forecasts.csv`.

### 4.7 Live forecast snapshot (origin 2026-12-18, close 25,728.55)

Produced by `nifty_live_forecast.py` with live RSS news (256 headlines in
last 3 days, mean sentiment +0.13), Bank Nifty and Nifty IT Kronos paths:

| Horizon | Regime | Method | Expected return | Target | Calibrated 10–90% band |
|---:|---|---|---:|---:|---:|
| 21d | bull (trend_dist +7.15%) | gated 10/90 | −0.33% | 25,643 | 24,412 – 27,165 |
| 63d | bull | residual stack (damped 0.5) | +0.38% | 25,827 | 23,442 – 28,420 |

Raw Kronos was **−3.03% (21d)** and **−5.91% (63d)** from a bull-regime origin
— a clear live illustration of the contrarian prior. Raw Bank Nifty (−11.0%
/ −13.0%) and Nifty IT (−1.85% / −4.61%) forecasts were also strongly bearish;
after the same gated 10/90 overlay, Bank Nifty and Nifty IT are near flat
(63.6k / 32.3k at 21d). The unconstrained full ridge predicted +11.1% (21d)
and +13.7% (63d) at this extreme feature point, another reason to use strong
regularization/damping and not trade the raw ridge output. Artefacts:
`live/forecast_21d.csv/.md/.png` and `live/forecast_63d.csv/.md/.png`.

---

## 5. Recommendations and how to run

### Recommended forecast recipe

**1-month horizon (primary):** keep the regime-gated 10% Kronos / 90%
trailing-drift overlay on the original raw path settings (256 context,
sample_count 3, T=1.0, mean), with repaired volume data. Do not replace it
with the enriched ridge; use news/sector features for regime monitoring and
risk flags (e.g., fade extreme positive news sentiment, FII-selling events).

**3-month horizon:**
- For point accuracy: apply the **damped residual stack** (0.5 × causal
  ridge prediction of gated-overlay error using technical + macro + Bank/IT
  prediction features, trained only on ended forecasts, λ=25, min 60).
- For direction and ±2% bands: consider the **hybrid 50/50 gated + full-ridge
  end path** (63.9% direction, 25% ±2% hit), but re-validate on more history
  because its development-period sample was small.
- Use empirical residual quantiles for 10–90% bands; never report raw
  sampled-path bands as calibrated.

**Sector forecasts:** Bank Nifty and Nifty IT Kronos paths are available for
context/feature use; raw sector forecasts are noisy (IT especially) and need
the same drift/gating overlay before any practical use.

### Commands

```powershell
# 1. Fetch market/sector/macro data and repair volumes
python -m nifty_improve.data

# 2. Fetch historical news (resumable monthly cache) and score/analyze impact
python nifty_news_sentiment.py fetch --start 2012-01-01
python nifty_news_sentiment.py analyze

# 3. Generate cached Kronos forecasts (Nifty median-5 + bands, Bank/IT median-3)
python -m nifty_improve.generate_forecasts --asset nifty --tag med5_T10 --sample-count 5 --aggregate median --bands
python -m nifty_improve.generate_forecasts --asset banknifty --tag med3_T10 --sample-count 3 --aggregate median
python -m nifty_improve.generate_forecasts --asset niftyit --tag med3_T10 --sample-count 3 --aggregate median

# 4. Run the walk-forward evaluation and save summary tables/charts
python nifty_improve_backtest.py

# 5. Live forecast (latest data + live RSS news + Bank Nifty/Nifty IT + bands)
python nifty_live_forecast.py --horizon 21
python nifty_live_forecast.py --horizon 63

# 6. Optional fine-tuning of Kronos-base predictor on Nifty daily bars
$env:PYTHONPATH=".;finetune_csv"
python finetune_csv/train_sequential.py --config finetune_csv/configs/config_nifty50_daily.yaml
```

Key artifacts under `nifty_analysis/improved/`:
`IMPROVEMENTS_REPORT.md`, `improved_summary.csv`, `improved_forecasts.csv`,
`band_coverage.csv`, `sector_forecast_summary.csv`, `news_impact.csv`,
`news_event_study.csv`, `ridge_full_coefficients.csv`, `improved_variants.png`,
and `live/forecast_*.csv|md|png`.

---

## 6. Limitations

- Overlapping walk-forward windows and small evaluation cells (especially
  3-month n=36 and regime sub-cells) limit statistical power.
- Google News archive coverage is sparse before ~2017 and reflects the
  currently indexed archive, not a complete historical newswire; live RSS
  feeds only cover recent headlines.
- The rule-based sentiment lexicon is transparent and auditable but coarse;
  a finance-tuned transformer may extract more signal.
- The ridge stack is linear and trained on a few hundred overlapping samples.
  Feature coefficients are hypothesis-generating, not causal.
- No transaction costs, slippage, taxes, position sizing or strategy backtest
  are included. A flat/drift baseline is hard to beat on an upward-drifting
  index.
- Kronos fine-tuning is provided as a pipeline; results should be validated
  with the same walk-forward protocol before deployment.
- This is research, not investment advice.
