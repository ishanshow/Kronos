# V2 — Options / F&O / Flows / Breadth Implementation and Retest

**Branch:** `feature/nifty-accuracy-improvements`  
**Evaluation:** same 223 daily walk-forward origins (2018–2026 eval: 73 1m, 36 3m) plus the November and December 2026 case tests. All models are causal: losses are trained only on forecasts whose **end_date <= origin_date**; foreign cash-flow data is lagged one trading day; option-chain bhavcopy and participant OI are treated as post-close EOD data available before the next session.

## 1. New data implemented

| Data | Coverage / source | Features |
|---|---|---|
| **NSE F&O bhavcopy** (old + UDiFF formats) | 152 unique origin dates + Nov/Dec case origins + latest bar; 2018–2026 all available | ATM IV (CE/PE/avg), IV skew (3% OTM put − call), IV term structure, PCR (OI near expiry, volume near, all expiries), ATM straddle %, max-pain gap, call/put OI walls, call/put OI change %, futures annualized basis, futures OI/volume/chg |
| **NSE participant-wise OI** | 180 of 223 origins (100% of 2018+ eval; pre-2014/2017 gaps) | FII/DII/Pro/Client index futures net long-short ratio, FII index-option bullish ratio, FII total net ratio, 5d/21d changes |
| **FPI / FII-DII cash flows** | NSDL daily FPI flows 2004–2026; 2026 FII/DII cash via ChartMine | FPI 1d/5d/21d net and z-scores; 2026 FII/DII cash 1d/5d/21d (lagged 1 day) |
| **Breadth** | 49 Nifty 50 constituents daily + Nifty Midcap 50 via Yahoo | % advancing, net advance-decline, % above 20/50/200-DMA, breadth thrust changes, net new 52w highs-lows, equal-weight momentum, dispersion, midcap relative strength |

Validation: our bhavcopy PCR (nearest expiry), max-pain strike and spot matched the independent ChartMine open-data PCR file exactly on overlapping dates (e.g. 2025-04-08 PCR 0.7478 vs 0.7478; 2026-10-30 1.6238 vs 1.6238; 2026-11-30 max pain 25,900 vs 25,900).

## 2. Models added

- **1m: Adaptive online expert hedge** (`hedge_1m`): combines four experts — raw Kronos, gated 10/90, drift-only, flat — weighting each by inverse recent realized MAPE^4 over the last 20 ended same-horizon forecasts; neutral regime uses raw Kronos directly.
- **3m: Causal residual/ridge ensembles** trained on features including options, breadth, participant positioning and flows:
  - `resid_brd_d1`: breadth residual stack on gated overlay (λ=25, damp 1.0)
  - `resid_opt_brd_part_d0.5`: options+breadth+participant residual stack (λ=25, damp 0.5)
  - `ridge_opt_brd`: direct return ridge with options+breadth features, applied as ramp to gated path (λ=100)
  - `ens_resid`: average of the two residual-stack adjustments (recommended balanced 3m)
  - `ens_resid_ridge`: residual + ridge average
- **Conditional conformal bands**: global vs volatility-scaled vs trend-regime-conditioned prior residual quantiles.

## 3. Walk-forward retest results (evaluation 2018–2026)

### 1-month horizon (n=73)

| Variant | Median MAPE | Mean MAPE | Direction | ±2% hit | Beat naive | Bias |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 1.86% | 2.54% | n/a | 37.0% | 9.6% | −0.49% |
| Gated 10/90 (previous best) | 1.88% | 2.57% | **61.6%** | 38.4% | 48.0% | +0.23% |
| **V2 adaptive hedge (recommended 1m)** | **1.80%** | 2.60% | 60.3% | **39.7%** | **49.3%** | **+0.10%** |
| V2 resid-all-new (damp 0.25) | **1.71%** | 2.58% | 56.2% | 38.4% | 41.1% | +0.31% |
| V2 resid options+breadth+participant (damp 0.5) | 2.06% | 2.74% | 50.7% | **42.5%** | 42.5% | +0.41% |
| V2 residual ensemble (`ens_resid`) | 2.23% | 2.83% | 45.2% | 37.0% | 39.7% | +0.24% |
| Raw Kronos | 4.32% | 5.44% | 47.9% | 17.8% | 20.6% | −3.56% |

Development-period check (n=76): hedge 1m median MAPE **2.51% vs 2.72% gated** (−7.7%), hit2 27.6% vs 29.0%, beat-naive 47.4% vs 42.1%; so the hedge improvement is present in both dev and eval, though modest.

### 3-month horizon (n=36)

| Variant | Median MAPE | Mean MAPE | Direction | ±2% hit | Beat naive | Bias | Win vs raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gated 10/90 (previous best) | 3.42% | 4.39% | 58.3% | 8.3% | 52.8% | +0.14% | 63.9% |
| **V2 residual breadth (`resid_brd_d1`)** | **2.83%** | **4.23%** | 55.6% | 13.9% | 50.0% | +0.13% | 75.0% |
| **V2 residual ensemble (`ens_resid`, recommended 3m)** | **2.86%** | 4.30% | 61.1% | 11.1% | 52.8% | +0.36% | 75.0% |
| V2 residual options+breadth+participant | 2.93% | 4.38% | 61.1% | 8.3% | 50.0% | +0.60% | 77.8% |
| V2 ridge options+breadth (`ridge_opt_brd`) | 2.97% | 4.37% | **66.7%** | **16.7%** | **55.6%** | −0.14% | 72.2% |
| V2 residual + ridge ensemble (`ens_resid_ridge`) | 3.14% | 4.27% | **69.4%** | 13.9% | 55.6% | +0.09% | 75.0% |
| Raw Kronos | 5.04% | 7.43% | 52.8% | 2.8% | 27.8% | −6.40% | 0% |

Development-period check (comparable n=17): gated median MAPE 3.12%; `resid_brd_d1` 2.88%, `ens_resid` 2.59%, `resid_opt_brd_part` 2.50%, `ridge_opt_brd` 2.96%. The 3m MAPE improvement is present in both dev and eval; direction/hit-rate cells remain noisy with n=17/36.

**What improved relative to the previous best (gated 10/90):**
- 1m: adaptive hedge cuts median MAPE **1.88% → 1.80%** (−4.3%), raises ±2% hit **38.4% → 39.7%** and beat-naive **48.0% → 49.3%**, and reduces bias to +0.10%.
- 3m: residual ensemble cuts median MAPE **3.42% → 2.86%** (−16.4%), raises direction **58.3% → 61.1%**, ±2% hit **8.3% → 11.1%**, and beats the raw model on **75%** of origins (vs 63.9%). The options+breadth ridge reaches **66.7% direction / 16.7% ±2% hit**; `ens_resid_ridge` reaches **69.4% direction**.
- Options/futures features alone (`tm_options`, earlier table) lifted 3m direction from 58% to ~69% and ±2% hit to 22–31%, showing they carry real signal; breadth drives most of the 3m MAPE reduction. News remains weak/mixed; flows and participant OI help mainly as part of the residual stack.

## 4. Conditional 10–90% bands (nominal coverage 80%)

| Period / horizon | Method | End cover | Path cover | Avg end width |
|---|---|---:|---:|---:|
| Eval 1m (n=73) | Global | 83.6% | 66.4% | 12.77% |
| Eval 1m | **Vol-scaled** | 78.1% | 58.9% | 11.65% |
| Eval 1m | **Regime-conditioned** | **79.5%** | 60.9% | **11.42%** |
| Eval 3m (n=33) | Global | 87.9% | 74.0% | 28.81% |
| Eval 3m | Vol-scaled | 84.8% | 68.7% | 26.25% |
| Eval 3m | Regime-conditioned | 87.9% | 69.4% | **23.92%** |

Conditional bands get end-of-horizon coverage close to the nominal 80% with narrower average width than the global band (regime-conditioned 1m 11.42% vs 12.77%; 3m 23.92% vs 28.81%). On the December case, volatility-scaled coverage improved to **78.6%** vs 71.4% global.

## 5. November / December 2026 case retest

| Case | Model | Path MAPE | End error | Direction | ±2% hit | Band cover (global / vol / regime) |
|---|---|---:|---:|---:|---:|---:|
| **Nov 2026** (origin 30 Oct, bear) | Gated old | 8.24% | −12.02% | Wrong | No | 0% / 0% / 0% |
| | V2 adaptive hedge | 8.16% | −11.85% | Wrong | No | 0% / 0% / 0% |
| | V2 resid-all-new | 7.75% | −11.12% | Correct | No | 0% / 0% / 0% |
| | Raw Kronos | 4.46% | −6.05% | Correct | No | 0% / 0% / 0% |
| **Dec 2026** (origin 30 Nov, realized 1–18 Dec) | Gated old | 0.89% | +0.92% | Correct | Yes | 71.4% / 78.6% / 71.4% |
| | V2 adaptive hedge | 0.96% | +1.03% | Correct | Yes | 71.4% / 78.6% / 71.4% |
| | V2 resid-all-new | **0.60%** | **+0.26%** | Correct | Yes | 71.4% / 78.6% / 71.4% |
| | Raw Kronos | 3.31% | −5.76% | Correct | No | 71.4% / 78.6% / 71.4% |

**Honest conclusion:** the new options/participant/breadth data did **not** fix the November regime-break failure. At the 30 Oct origin the adaptive hedge gave raw only 5% weight (gated 33%, flat 33%, drift 28%) because recent realized performance favored the trend-following/flat experts; all bands missed the +13.4% rally. This is a structural limitation of backward-looking weighting and historical residual calibration. On the December case the V2 residual model was even better than gated (0.60% vs 0.89% MAPE through 18 Dec), and volatility-scaled bands covered more of the path (78.6% vs 71.4%).

## 5b. V2 live forecast snapshot (origin 2026-12-18, close 25,728.55)

- Regime: bull (trend_dist +7.15%, trailing drift −0.0017%/day)
- **V2 adaptive hedge target: 25,657 (−0.28%)** vs original gated 25,643 (−0.33%) and raw Kronos 24,960 (−2.99%)
- Hedge weights: raw 5.4%, gated 32.9%, drift 27.0%, flat 34.7%
- Conditional 10–90% band: regime **24,223–26,853** (vol-scaled 23,909–27,119)
- New-data snapshot: PCR 0.92, ATM IV 10.5%, IV skew +1.3%, futures annualized basis +11.9%, FII index futures net ratio −0.51, breadth 78% above 50-DMA, FPI 21d flow z +1.46.
- Artifacts: `nifty_analysis/improved/v2/live/v2_forecast_21d.csv|md|png`;
  script `nifty_v2_live_forecast.py`.

## 6. Files / commands

- Data modules: `nifty_improve/derivatives.py`, `nifty_improve/breadth.py`, extended `nifty_improve/features.py`, weighted `RidgeModel` in `nifty_improve/modeling.py`.
- Data prep: `python nifty_v2_prepare.py` (refreshes breadth, bhavcopy options, participant OI, flows).
- Retest: `python nifty_v2_backtest.py` → `nifty_analysis/improved/v2/v2_summary.csv`, `v2_forecasts.csv`, `v2_band_coverage.csv`, `v2_variants.png`.
- Case retest: `python nifty_v2_case_validation.py` → `nifty_analysis/improved/v2/cases/`.
- Live V2 forecast: `python nifty_v2_live_forecast.py` → `nifty_analysis/improved/v2/live/`.
- Limits: participant OI missing for some pre-2014/2017 dev origins; DII cash history only 2026 (FPI long history used); Nifty option archives start 2008 in our origin set and can be sparse; breadth uses current Nifty 50 membership (minor survivorship bias); overlapping windows and small eval samples remain; no transaction costs. November-like regime breaks remain a known failure mode.
