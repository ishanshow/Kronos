# Case validation — November and December 2026 Nifty 50 forecasts

All forecasts use only data up to the stated origin (no lookahead) and the
recommended 1-month model: Kronos-base raw path (256-bar context, 3 samples,
T=1.0, mean) with the regime-gated 10/90 trailing-drift overlay, plus
empirically calibrated 10-90% bands from prior realized residuals (n=72,
q10=-4.97%, q90=+5.77%). Dates are a 21-business-day grid (NSE holidays such
as 10/24 Nov and 25 Dec mean slightly fewer actual sessions).

## 1. November 2026 — origin 30 Oct 2026, close 23,053.1 (bear regime)

- Regime: bear, trend_dist -4.11% below 200-DMA, trailing 252-day drift
  -0.046%/day.
- Forecast (21 business days, Nov 2–30):
  - Gated 10/90 end **23,006** (-0.21%)
  - Raw Kronos end **24,567** (+6.57%)
  - Calibrated 10–90% end band **21,891 – 24,372**
- Actual: Nifty rallied to **26,150.55** on 30 Nov 2026 (**+13.44%**).

| Model | Path MAPE | MAE | RMSE | End error | Dir. correct | ±2% hit | Band path cover |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Kronos | 4.46% | 1,127 | 1,173 | -6.05% | Yes | No | 0% |
| **Gated 10/90** | **8.24%** | 2,089 | 2,207 | **-12.02%** | **No** | No | 0% |
| Drift only | 8.66% | 2,196 | 2,325 | -12.69% | No | No | — |
| Flat last close | 8.21% | 2,081 | 2,197 | -11.84% | No | No | — |

**Result: inaccurate.** November was a sharp bear-to-bull reversal. The gated
overlay anchored 90% to the bearish trailing drift and completely missed the
+13.4% rally; the raw Kronos path was directionally correct and materially
closer (~4.5% MAPE), though it still under-predicted the level. The calibrated
band also failed to contain the rally (0% coverage) — a regime-break month.

## 2. December 2026 — origin 30 Nov 2026, close 26,150.6 (bull regime)

- Regime: bull, trend_dist +8.94%, trailing drift +0.001%/day.
- Forecast (21 business days, Dec 1–29):
  - Gated 10/90 end **25,926** (-0.86%)
  - Raw Kronos end **23,831** (-8.87%)
  - Calibrated 10–90% end band **24,669 – 27,465**
- Actual available through **18 Dec 2026**: close **25,728.55** (-1.61% from
  origin), 14 trading sessions realized.

| Model | Path MAPE (Dec 1–18) | MAE | RMSE | End error at 18 Dec | Dir. correct | ±2% hit | Band path cover |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Kronos | 3.31% | 855 | 974 | -5.76% | Yes | No | 71% |
| **Gated 10/90** | **0.89%** | **229** | **261** | **+0.92%** | **Yes** | **Yes** | **71%** |
| Drift only | 1.36% | 349 | 370 | +1.66% | No | Yes | 71% |
| Flat last close | 1.34% | 346 | 367 | +1.64% | No | Yes | 71% |

**Result: accurate through 18 December.** Path error under 1%, endpoint within
±2% (last actual close 25,728.55 vs forecast path ~25,965 on 18 Dec), correct
down direction, and the actual path stayed inside the calibrated band on 71%
of realized days. Remaining December (19–29 Dec, business-day grid) is still
a projection: gated path eases to **~25,926** with band **24,669–27,465**;
raw Kronos stays much more bearish at **~23,831** and should not be used raw.

## Artifacts

- `nov_2026_forecast_vs_actual.csv` / `.png`
- `dec_2026_forecast_vs_actual.csv` / `.png`
- `nov_2026_metrics.csv`, `dec_2026_metrics.csv`, `case_summary.csv`
- Script: `nifty_case_validation.py`
