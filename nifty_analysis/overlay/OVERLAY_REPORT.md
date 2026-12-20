# Improving Kronos-base on Nifty 50 — Indicator & Bias Overlays

**Goal:** Improve the accuracy of Kronos-base forecasts by adding bias/indicator overlays on top of the raw path.

**Data:** Nifty 50 daily, 2007–2026.
**Windows:** The same walk-forward windows as the base study: 149 one-month and 74 three-month daily forecasts. Full paths were regenerated (223 forecasts, 7,791 daily rows).
**Protocol:** All corrections are causal. Nothing uses future data. Parameters are selected on **2008–2017** and reported on **2018–2026**.
**Model:** `NeoQuasar/Kronos-base`, `sample_count=3`, T=1.0, top_p=0.9, 256-bar context.

---

## 1. Headline result

The biggest improvement does **not** come from adding more indicators to the raw path. It comes from **shrinking the path toward a simple trailing-drift baseline, but only outside neutral regimes**.

**Recommended overlay: regime-gated 10% Kronos / 90% drift**

- If `|close / SMA200 − 1| ≤ 2%` (neutral): use the **raw Kronos path**.
- Otherwise (bull or bear): use **0.10 × Kronos path + 0.90 × drift path**.
- Drift path: `last_close × exp(μ × t)`, where `μ` is the mean daily log return over the trailing 252 sessions.

### Out-of-sample results (2018–2026)

| Horizon | Variant | Median MAPE | Mean MAPE | Direction | ±2% hit | Beat naive | Wins vs base | Bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 month | Kronos-base | 4.32% | 5.44% | 47.9% | 17.8% | 20.6% | — | −3.56% |
| 1 month | **Gated 10/90** | **1.88%** | **2.57%** | **61.6%** | **38.4%** | **48.0%** | **67.1%** | **+0.23%** |
| 1 month | Pure drift | 1.95% | 2.67% | 53.4% | 37.0% | 35.6% | 72.6% | +0.61% |
| 1 month | Pure flat | 1.86% | 2.54% | n/a | 37.0% | 9.6% | 79.5% | −0.49% |
| 3 months | Kronos-base | 5.04% | 7.43% | 52.8% | 2.8% | 27.8% | — | −6.40% |
| 3 months | **Gated 10/90** | **3.42%** | **4.39%** | **58.3%** | 8.3% | **52.8%** | **63.9%** | **+0.14%** |
| 3 months | Pure drift | 3.92% | 4.93% | 50.0% | 5.6% | 36.1% | 66.7% | +1.35% |
| 3 months | Pure flat | 3.90% | 4.32% | n/a | 13.9% | 2.8% | 72.2% | −2.29% |

The overlay **halves the 1-month median error** (4.32% → 1.88%) and **cuts the 3-month error by a third** (5.04% → 3.42%). It also removes the downward level bias and improves horizon direction.

> The flat baseline has no directional call (n/a). Pure drift is the fair "random walk with drift" comparison.

### The improvement is concentrated in trending regimes

| Horizon | Regime | Baseline MAPE | Gated 10/90 MAPE | Direction base → overlay | ±2% hit base → overlay | Bias base → overlay |
|---|---|---:|---:|---:|---:|---:|
| 1 month | Bull | 4.87% | **1.58%** | 39.6% → **60.4%** | 8.3% → **39.6%** | −7.46% → **+0.35%** |
| 1 month | Bear | 3.20% | **2.55%** | 80.0% → 80.0% | 26.7% → 26.7% | +6.12% → −0.45% |
| 1 month | Neutral | 1.72% | 1.72% | 40.0% → 40.0% | 50.0% → 50.0% | +0.65% → +0.65% |
| 3 months | Bull | 7.35% | **3.29%** | 41.7% → **54.2%** | 0.0% → **12.5%** | −8.65% → +2.99% |
| 3 months | Bear | 4.25% | 5.02% | 100% → 80% | 20.0% → 0.0% | −0.25% → −9.07% |
| 3 months | Neutral | 2.65% | 2.65% | 57.1% → 57.1% | 0.0% → 0.0% | −3.05% → −3.05% |

The neutral regime is left untouched because the raw model is already good there. The 3-month bear cell is based on only 5 forecasts and is the one place the overlay looks worse; treat it as noise.

![Overlay comparison](overlay_variants.png)
![Examples](overlay_examples.png)

---

## 2. What worked, what didn't

### Worked: heavy blend with a drift baseline

The raw Kronos path is too noisy and too contrarian. Blending it with a simple trailing-drift path:

- removes most of the level bias,
- reduces path error by 35–55%,
- raises the ±2% hit rate,
- keeps a small amount of model information for direction.

The optimal model weight is only **10%**. A 25% weight gives similar or slightly worse error; a 50% weight drifts back toward the raw model's bias.

### Worked: regime gating

The model's sweet spot is **neutral/range-bound** markets. In neutral regimes the raw model has 1.72% (1m) and 2.65% (3m) median MAPE, far better than the blend. So the overlay should be conditional:

- neutral → raw Kronos,
- bull/bear → 10% Kronos + 90% drift.

This is why the gated variant beats both the raw model and the ungated blend.

### Partially worked: indicator stacking

A walk-forward ridge model was trained on prior forecasts only, using:

`model predicted return`, 200-DMA distance, 50/200-DMA ratio, 21/63-day momentum z-scores, volatility ratio, RSI, ATR%, India VIX percentile, VIX 5-day change, S&P 500 21-day return, USD/INR 21-day return, crude 21-day return, Bank Nifty relative strength, and horizon.

**Out-of-sample (2018–2026):**

| Horizon | Median MAPE | Direction | ±2% hit | Beat naive | Bias |
|---|---:|---:|---:|---:|---:|
| 1 month | 2.78% | 49.3% | 34.3% | 30.1% | +0.14% |
| 3 months | 3.83% | 55.6% | **22.2%** | 30.6% | +0.54% |

The stack clearly beats the raw model and removes the bias, but it does **not** beat the simple gated blend on median error. Its advantage is the 3-month ±2% hit rate (22.2% vs 8.3% for the gated blend), so it is useful if calibrated end-point bands matter.

**Top standardized ridge coefficients (in-sample interpretation, 2018–2026):**

| Feature | Coefficient | Interpretation |
|---|---:|---|
| model predicted return | +0.0148 | small positive weight |
| VIX 5-day change | +0.0134 | rising VIX → higher forward return (bounce) |
| horizon | +0.0132 | longer horizon → higher drift |
| 200-DMA distance | +0.0122 | trend-following tilt (corrects the model's fade) |
| RSI | +0.0114 | momentum/trend tilt |
| volatility ratio | +0.0098 | high vol → higher expected return |
| USD/INR 21-day return | −0.0094 | INR depreciation → lower Nifty return |
| 21-day momentum z | −0.0070 | short-term mean reversion |
| VIX percentile | −0.0063 | high VIX level → slightly lower return |
| crude 21-day return | +0.0047 | mild positive |
| Bank Nifty relative strength | −0.0046 | mild contrarian |
| S&P 500 21-day return | +0.0029 | weak |
| ATR% | +0.0019 | weak |
| 50/200-DMA ratio | +0.0017 | weak |
| 63-day momentum z | −0.0004 | negligible |

The weights are small: the stack is mostly an intercept/drift model with indicator tilts, not a new alpha source. Treat the signs as hypotheses, not causal facts.

### Didn't work as a primary fix: trend tilt / bias correction alone

- **Trend tilt** (50/200-DMA + momentum + slope, alpha up to 1.5): improved bias in bull regimes but still left large errors. Out-of-sample median 3.01% (1m) and 5.03% (3m), worse than the gated blend.
- **Rolling bias correction** (median residual from prior forecasts): removed the bias but did not improve median path error (2.98% at 1m; 5.74% at 3m). It can complement a blend, not replace it.

### The uncomfortable finding

A **pure flat forecast** (last close carried forward) has a median MAPE of 1.86% at 1 month and 3.90% at 3 months. A **pure drift baseline** gets 1.95% and 3.92%. The raw Kronos path gets 4.32% and 5.04%.

In other words, on Nifty daily data, **most of the "improvement" is shrinkage toward a random-walk/drift baseline**, not new predictive information. Kronos adds a small directional tilt, especially at 3 months and in bull regimes, but it is not a strong point forecaster on this index.

---

## 3. Why the raw model needs an overlay

From the base study:

- It predicted an up move only **29.6%** of the time while Nifty rose **58.6%** of the time.
- In bull regimes it predicted up **0–4%** of the time.
- In bear regimes it predicted up **96–100%** of the time.
- Median signed end error was **−4.1%**.

This is a **contrarian mean-reversion bias**. It works in neutral/range-bound markets and fails in sustained trends. A drift/blend overlay directly counteracts it; regime gating preserves the cases where it works.

The model also has no explicit "elapsed time" feature (only minute/hour/weekday/day/month), so path spacing and regime shifts are hard for it to represent. It was not fine-tuned on Nifty.

---

## 4. Recommended implementation

### Simple, robust overlay (best risk/effort)

```python
# indicators at the forecast origin (last close in history)
sma200 = close.rolling(200).mean().iloc[-1]
trend_dist = close.iloc[-1] / sma200 - 1
neutral = abs(trend_dist) <= 0.02

# trailing drift baseline
mu = np.log(close).diff().tail(252).mean()
drift_path = last_close * np.exp(mu * np.arange(1, h + 1))

# Kronos path from predictor.predict(...)
if neutral:
    final_path = kronos_path
else:
    final_path = 0.10 * kronos_path + 0.90 * drift_path
```

Use this for 1-month and 3-month daily forecasts. For a 1-week horizon, the raw model is closer to the baseline; test the gate there before applying it.

### If you want a probabilistic/band output

Use the **ridge stack** instead of the simple blend when you care about ±2% hit rates, especially at 3 months:

- 3-month ±2% hit rate improves from 2.8% (raw) to 22.2% (stack).
- Median error is 3.83% vs 3.42% for the gated blend.
- The stack is more complex and needs a retraining schedule; use strong regularization and expanding-window validation.

### Indicators worth adding to the gate

From the ridge coefficients and the base study, the most useful conditioning variables are:

1. **200-DMA distance / 50-200 DMA spread** — is the market trending or neutral?
2. **Realized volatility ratio** (21-day vs 252-day median) — high vol favors mean reversion; low vol favors drift/trend.
3. **India VIX level and 5-day change** — rising VIX often precedes bounces; high VIX changes the model's reliability.
4. **USD/INR 21-day return** — INR depreciation is a negative risk signal for Nifty.
5. **S&P 500 21-day return** — global risk appetite.
6. **Bank Nifty relative strength** — domestic cyclical leadership.
7. **RSI / 21-day momentum** — short-term mean reversion vs trend.

Do not throw all of them into a black-box model with 200 samples. Use them as **regime gates** first, then add a small regularized stack if you have more history.

---

## 5. How to improve further

1. **Fine-tune Kronos on Nifty.** This is the real fix for the contrarian bias. Use `finetune_csv/` with daily Nifty OHLCV, fine-tune the tokenizer and predictor, and re-run this walk-forward harness. A model trained on the local index should learn the drift/regime behavior that the overlay is currently patching by hand.
2. **Use more samples and the median, not the mean.** Kronos averages sampled paths internally. With `sample_count=10–20`, use the **median path** or quantiles rather than the mean; this reduces outlier drift and gives calibrated bands.
3. **Tune sampling per regime.** Lower T in neutral regimes (less noise), higher T in high-vol regimes (more diversity). Test top_p and sample_count on the same walk-forward split.
4. **Ensemble small + base.** The small model was better on some 2026 windows; a median of small/base forecasts may be more robust than either.
5. **Model returns, not levels.** Convert to log returns, apply the drift/blend/indicator tilt in return space, then rebuild prices. This makes calibration and position sizing cleaner.
6. **Add breadth and flow data.** FII/DII flows, advance-decline, sector breadth, and India VIX term structure are not in this study. They may improve the regime gate more than another price indicator.
7. **Evaluate as a strategy, not just MAPE.** Add transaction costs, signal thresholds, and position sizing. A model with modest MAPE can still be useful if its direction is right in specific regimes; a low-MAPE blend may be too close to "do nothing" to trade.

---

## 6. Caveats

- 223 forecasts, overlapping windows; the effective independent sample is much smaller. The 3-month results have only 36 evaluation forecasts.
- One index and one 18-year period. Regime definitions are simple rules (±2% around the 200-DMA, trailing volatility, momentum z-score).
- Parameters were selected on 2008–2017, but the development sample is small and the "best" overlay may not generalize.
- The ridge coefficients are in-sample and unstable; treat them as hypotheses.
- No transaction costs, slippage, or position sizing.
- The drift baseline is a strong benchmark in an index with a long-term upward drift. Beating "last close" or "drift" is the real test, not beating the raw model.

---

## 7. Files

| File | Contents |
|---|---|
| `overlay_forecasts.csv` | Per-forecast metrics for every variant |
| `overlay_summary.csv` | Aggregated dev/eval results |
| `overlay_by_regime.csv` | Chosen overlay vs baseline by trend regime |
| `overlay_variants.png` | Median MAPE by variant, 1m and 3m |
| `overlay_examples.png` | Bull-regime correction and neutral-regime pass-through |
| `paths.csv` | Full regenerated Kronos paths |
| `meta.csv` | Forecast metadata |
| `external_features.csv` | India VIX, S&P 500, USD/INR, crude, US 10Y, DXY, Bank Nifty features |
| `../nifty_overlay_study.py` | Path regeneration |
| `../nifty_overlay_analysis.py` | Overlay construction and evaluation |

**Reproduce:**

```powershell
.\.venv\Scripts\python.exe nifty_overlay_study.py
.\.venv\Scripts\python.exe nifty_overlay_analysis.py
```
