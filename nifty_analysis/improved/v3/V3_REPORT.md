# V3 report: stock-level aggregation, orthogonal data and causal weighting

Generated 2026-12-21 03:13 · runtime 22.8s

## Data added

- Nifty 50 constituents: top-15 free-float panel with 11-15 active names per origin (point-in-time membership, free-float weighted; mean weight coverage 55.2% dev / 68.6% eval).
- Phase-3 features: 69 daily features (global rates/risk, ETFs, stock F&O, option tails, news uncertainty, constituent breadth).
- Stock aggregate features: 14 features per origin/horizon.
- Live dashboard: all 50 current constituents forecast with batched Kronos (21d/63d) for the constituent page.

## Model selection (pre-registered rule: keep a new block only if it improves out-of-sample
median MAPE and probabilistic scores without degrading risk; otherwise keep V2 and use V3 for attribution)

- **1M:** baseline V2 adaptive hedge 1.80% median MAPE (direction 60.3%, ±2% hit 39.7%). `resid_alt_all_d0.25` ties at 1.80% but has lower ±2% hit (34.2%); `resid_stock_pure_d0.5` is 1.82% with higher direction (63.0%) and ±2% hit (42.5%) but no median MAPE gain; `bma_v3` is worse (1.98%).
- **3M:** baseline V2 residual ensemble 2.84% median MAPE (direction 63.9%, ±2% hit 11.1%). Best new stock variant `resid_stock_d1` is 2.91% median but improves ±2% hit to 19.4%; `ridge_stock` reaches 25.0% ±2% hit but median MAPE is 3.28%; `resid_alt_all_d0.25` is 3.50%; `bma_v3` is 3.02%.
- **Probabilistic:** differences are within noise. 1M Brier 0.236 (`resid_alt_all`) vs 0.239 (V2 hedge); 3M Brier 0.217 (`resid_alt_all`, n=32) vs 0.218 (`ens_resid`, n=32) and 0.227 (`bma_v3`). 80% interval coverage is 79-90% across variants.
- **Decision:** the V2 central model and 25/75 probability mixture remain the live headline forecast. Stock aggregation and Phase-3 data are retained for attribution, risk diagnostics and future research, and the dashboard exposes the full negative/mixed V3 evidence table rather than hiding it.

## Evaluation (2018-2026, eval)

### Path accuracy

| Horizon | Variant | n | Median MAPE | Mean MAPE | Direction | ±2% hit | Beat naive | Bias | Win vs raw |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | resid_all_new_d0.25 | 73 | 1.75% | 2.64% | 56.2% | 39.7% | 43.8% | +0.05% | 72.6% |
| 21 | hedge_1m | 73 | 1.80% | 2.60% | 60.3% | 39.7% | 49.3% | +0.10% | 67.1% |
| 21 | resid_alt_all_d0.25 | 73 | 1.80% | 2.62% | 60.3% | 34.2% | 38.4% | +0.09% | 72.6% |
| 21 | resid_stock_pure_d0.5 | 73 | 1.82% | 2.65% | 63.0% | 42.5% | 45.2% | +0.36% | 78.1% |
| 21 | resid_altmacro_etf_d0.25 | 73 | 1.85% | 2.61% | 60.3% | 35.6% | 42.5% | +0.18% | 74.0% |
| 21 | resid_v3_all_d0.25 | 73 | 1.85% | 2.68% | 56.2% | 35.6% | 39.7% | +0.09% | 71.2% |
| 21 | flat | 73 | 1.86% | 2.54% | 0.0% | 37.0% | 9.6% | -0.49% | 79.5% |
| 21 | gated | 73 | 1.88% | 2.57% | 61.6% | 38.4% | 47.9% | +0.23% | 67.1% |
| 21 | resid_stock_d0.5 | 73 | 1.93% | 2.66% | 56.2% | 39.7% | 42.5% | +0.42% | 72.6% |
| 21 | ridge_stock | 73 | 1.94% | 2.69% | 57.5% | 46.6% | 49.3% | +0.70% | 79.5% |
| 21 | drift | 73 | 1.95% | 2.67% | 53.4% | 37.0% | 35.6% | +0.61% | 72.6% |
| 21 | bma_v3 | 73 | 1.98% | 2.67% | 49.3% | 38.4% | 38.4% | +0.13% | 72.6% |
| 21 | resid_sfut_d0.5 | 73 | 1.98% | 2.73% | 49.3% | 38.4% | 46.6% | -0.17% | 69.9% |
| 21 | ridge_opt_brd | 73 | 2.01% | 2.74% | 49.3% | 41.1% | 45.2% | -0.13% | 76.7% |
| 21 | resid_cbreadth_d0.5 | 73 | 2.02% | 2.67% | 53.4% | 34.2% | 38.4% | +0.11% | 72.6% |
| 21 | resid_opt2_d0.5 | 73 | 2.03% | 2.79% | 53.4% | 32.9% | 43.8% | +0.17% | 69.9% |
| 21 | resid_opt_brd_part_d0.5 | 73 | 2.08% | 2.82% | 45.2% | 37.0% | 39.7% | +0.03% | 68.5% |
| 21 | resid_altmacro_etf_d0.5 | 73 | 2.10% | 2.67% | 53.4% | 41.1% | 47.9% | +0.30% | 69.9% |
| 21 | ens_v3_broad | 73 | 2.12% | 2.71% | 45.2% | 37.0% | 42.5% | +0.11% | 72.6% |
| 21 | resid_stock_d1 | 73 | 2.18% | 2.99% | 58.9% | 32.9% | 39.7% | +0.67% | 75.3% |
| 21 | ens_v3 | 73 | 2.28% | 2.89% | 45.2% | 34.2% | 39.7% | +0.19% | 72.6% |
| 21 | ens_resid | 73 | 2.32% | 2.87% | 43.8% | 35.6% | 35.6% | +0.04% | 72.6% |
| 21 | resid_brd_d1 | 73 | 2.36% | 3.02% | 41.1% | 24.7% | 37.0% | +0.08% | 71.2% |
| 21 | ens_stock_brd | 73 | 2.36% | 2.78% | 46.6% | 38.4% | 41.1% | +0.25% | 75.3% |
| 21 | raw | 73 | 4.32% | 5.44% | 47.9% | 17.8% | 20.5% | -3.56% | 0.0% |
| 63 | resid_brd_d1 | 36 | 2.83% | 4.23% | 55.6% | 13.9% | 50.0% | +0.13% | 75.0% |
| 63 | ens_resid | 36 | 2.84% | 4.21% | 63.9% | 11.1% | 52.8% | +0.19% | 75.0% |
| 63 | resid_stock_d1 | 36 | 2.91% | 4.14% | 63.9% | 19.4% | 50.0% | +0.98% | 77.8% |
| 63 | ens_v3 | 36 | 2.93% | 4.21% | 63.9% | 11.1% | 55.6% | +0.36% | 75.0% |
| 63 | resid_opt_brd_part_d0.5 | 36 | 2.97% | 4.23% | 63.9% | 11.1% | 52.8% | +0.26% | 75.0% |
| 63 | resid_sfut_d0.5 | 36 | 3.00% | 4.20% | 66.7% | 13.9% | 55.6% | +0.07% | 77.8% |
| 63 | ridge_opt_brd | 36 | 3.02% | 4.21% | 61.1% | 22.2% | 41.7% | -0.61% | 75.0% |
| 63 | bma_v3 | 36 | 3.02% | 4.18% | 63.9% | 8.3% | 58.3% | +0.08% | 77.8% |
| 63 | ens_stock_brd | 36 | 3.06% | 4.19% | 58.3% | 8.3% | 52.8% | +0.34% | 75.0% |
| 63 | ens_v3_broad | 36 | 3.07% | 4.19% | 61.1% | 8.3% | 58.3% | +0.18% | 75.0% |
| 63 | resid_stock_d0.5 | 36 | 3.10% | 4.19% | 66.7% | 11.1% | 55.6% | +0.55% | 80.6% |
| 63 | resid_cbreadth_d0.5 | 36 | 3.27% | 4.39% | 55.6% | 0.0% | 52.8% | +0.13% | 75.0% |
| 63 | ridge_stock | 36 | 3.28% | 4.15% | 61.1% | 25.0% | 50.0% | +0.17% | 69.4% |
| 63 | resid_opt2_d0.5 | 36 | 3.41% | 4.40% | 58.3% | 5.6% | 50.0% | +0.55% | 77.8% |
| 63 | resid_v3_all_d0.25 | 36 | 3.41% | 4.17% | 66.7% | 11.1% | 61.1% | +0.05% | 77.8% |
| 63 | gated | 36 | 3.42% | 4.39% | 58.3% | 8.3% | 52.8% | +0.14% | 63.9% |
| 63 | resid_all_new_d0.25 | 36 | 3.46% | 4.31% | 61.1% | 8.3% | 52.8% | +0.17% | 83.3% |
| 63 | hedge_1m | 36 | 3.49% | 4.24% | 58.3% | 8.3% | 52.8% | -0.86% | 63.9% |
| 63 | resid_alt_all_d0.25 | 36 | 3.50% | 4.16% | 63.9% | 8.3% | 52.8% | -0.20% | 77.8% |
| 63 | resid_altmacro_etf_d0.5 | 36 | 3.57% | 4.04% | 58.3% | 8.3% | 55.6% | +0.10% | 80.6% |
| 63 | resid_stock_pure_d0.5 | 36 | 3.60% | 4.32% | 66.7% | 16.7% | 52.8% | +0.72% | 75.0% |
| 63 | resid_altmacro_etf_d0.25 | 36 | 3.62% | 4.12% | 61.1% | 8.3% | 55.6% | -0.09% | 80.6% |
| 63 | flat | 36 | 3.90% | 4.32% | 0.0% | 13.9% | 2.8% | -2.29% | 72.2% |
| 63 | drift | 36 | 3.92% | 4.93% | 50.0% | 5.6% | 36.1% | +1.35% | 66.7% |
| 63 | raw | 36 | 5.04% | 7.43% | 52.8% | 2.8% | 27.8% | -6.40% | 0.0% |

### Development (2008-2017)

| Horizon | Variant | n | Median MAPE | Mean MAPE | Direction | ±2% hit | Beat naive |
|---:|---|---:|---:|---:|---:|---:|---:|
| 21 | resid_altmacro_etf_d0.25 | 35 | 1.98% | 2.48% | 54.3% | 31.4% | 42.9% |
| 21 | resid_alt_all_d0.25 | 35 | 1.99% | 2.47% | 57.1% | 28.6% | 48.6% |
| 21 | resid_v3_all_d0.25 | 35 | 2.04% | 2.51% | 48.6% | 28.6% | 42.9% |
| 21 | resid_altmacro_etf_d0.5 | 35 | 2.10% | 2.51% | 51.4% | 34.3% | 42.9% |
| 21 | resid_cbreadth_d0.5 | 35 | 2.11% | 2.55% | 48.6% | 34.3% | 48.6% |
| 21 | resid_all_new_d0.25 | 35 | 2.11% | 2.52% | 62.9% | 34.3% | 37.1% |
| 21 | ridge_stock | 35 | 2.13% | 2.77% | 45.7% | 25.7% | 40.0% |
| 21 | resid_opt2_d0.5 | 35 | 2.13% | 2.54% | 57.1% | 34.3% | 57.1% |
| 21 | ridge_opt_brd | 35 | 2.20% | 2.67% | 51.4% | 34.3% | 37.1% |
| 21 | resid_opt_brd_part_d0.5 | 35 | 2.22% | 2.61% | 54.3% | 42.9% | 51.4% |
| 21 | ens_v3_broad | 35 | 2.32% | 2.64% | 57.1% | 40.0% | 48.6% |
| 21 | resid_stock_pure_d0.5 | 35 | 2.33% | 2.57% | 51.4% | 25.7% | 31.4% |
| 21 | resid_sfut_d0.5 | 35 | 2.33% | 2.68% | 45.7% | 31.4% | 40.0% |
| 21 | resid_stock_d0.5 | 35 | 2.34% | 2.60% | 51.4% | 34.3% | 34.3% |
| 21 | ens_resid | 35 | 2.39% | 2.74% | 51.4% | 28.6% | 48.6% |
| 21 | flat | 76 | 2.41% | 3.32% | 0.0% | 23.7% | 10.5% |
| 21 | ens_v3 | 35 | 2.42% | 2.78% | 54.3% | 37.1% | 40.0% |
| 21 | ens_stock_brd | 35 | 2.43% | 2.73% | 45.7% | 34.3% | 37.1% |
| 21 | resid_brd_d1 | 35 | 2.46% | 2.92% | 48.6% | 28.6% | 40.0% |
| 21 | hedge_1m | 76 | 2.51% | 3.41% | 50.0% | 27.6% | 47.4% |
| 21 | drift | 76 | 2.57% | 3.38% | 52.6% | 26.3% | 51.3% |
| 21 | resid_stock_d1 | 35 | 2.62% | 2.86% | 42.9% | 34.3% | 37.1% |
| 21 | bma_v3 | 76 | 2.70% | 3.60% | 51.3% | 31.6% | 42.1% |
| 21 | gated | 76 | 2.72% | 3.55% | 48.7% | 28.9% | 42.1% |
| 21 | raw | 76 | 6.39% | 9.02% | 48.7% | 13.2% | 23.7% |
| 63 | resid_opt2_d0.5 | 17 | 2.53% | 3.96% | 70.6% | 35.3% | 64.7% |
| 63 | resid_sfut_d0.5 | 17 | 2.60% | 3.89% | 64.7% | 23.5% | 47.1% |
| 63 | ens_v3_broad | 17 | 2.61% | 3.99% | 64.7% | 29.4% | 47.1% |
| 63 | resid_opt_brd_part_d0.5 | 17 | 2.62% | 3.89% | 70.6% | 23.5% | 52.9% |
| 63 | ridge_opt_brd | 17 | 2.67% | 3.89% | 58.8% | 5.9% | 47.1% |
| 63 | resid_all_new_d0.25 | 17 | 2.68% | 3.78% | 70.6% | 35.3% | 70.6% |
| 63 | ens_resid | 17 | 2.69% | 4.06% | 64.7% | 29.4% | 52.9% |
| 63 | ens_v3 | 17 | 2.71% | 4.13% | 64.7% | 35.3% | 52.9% |
| 63 | ens_stock_brd | 17 | 2.74% | 4.09% | 64.7% | 29.4% | 47.1% |
| 63 | resid_stock_d0.5 | 17 | 2.75% | 3.95% | 76.5% | 23.5% | 52.9% |
| 63 | resid_brd_d1 | 17 | 2.88% | 4.25% | 64.7% | 35.3% | 52.9% |
| 63 | resid_v3_all_d0.25 | 17 | 2.89% | 3.80% | 70.6% | 35.3% | 58.8% |
| 63 | resid_alt_all_d0.25 | 17 | 2.90% | 3.84% | 64.7% | 29.4% | 52.9% |
| 63 | resid_altmacro_etf_d0.5 | 17 | 3.02% | 3.98% | 70.6% | 17.6% | 47.1% |
| 63 | resid_stock_pure_d0.5 | 17 | 3.02% | 3.77% | 76.5% | 23.5% | 76.5% |
| 63 | resid_cbreadth_d0.5 | 17 | 3.10% | 4.03% | 64.7% | 23.5% | 47.1% |
| 63 | resid_altmacro_etf_d0.25 | 17 | 3.10% | 3.88% | 76.5% | 29.4% | 52.9% |
| 63 | ridge_stock | 17 | 3.29% | 3.85% | 58.8% | 5.9% | 58.8% |
| 63 | resid_stock_d1 | 17 | 3.33% | 4.20% | 70.6% | 47.1% | 47.1% |
| 63 | flat | 38 | 3.57% | 5.52% | 0.0% | 10.5% | 2.6% |
| 63 | gated | 38 | 3.71% | 6.15% | 63.2% | 15.8% | 47.4% |
| 63 | bma_v3 | 38 | 3.82% | 6.18% | 60.5% | 13.2% | 44.7% |
| 63 | hedge_1m | 38 | 4.05% | 5.86% | 65.8% | 15.8% | 50.0% |
| 63 | drift | 38 | 4.06% | 6.35% | 55.3% | 10.5% | 44.7% |
| 63 | raw | 38 | 8.69% | 11.55% | 42.1% | 7.9% | 23.7% |

### Probabilistic scores (eval; 25% model / 75% climatology mixture)

| Horizon | Variant | n | Brier | Pinball (log ×100) | 80% cover | 50% cover | 80% width |
|---:|---|---:|---:|---:|---:|---:|---:|
| 21 | resid_alt_all_d0.25 | 73 | 0.236 | 1.06 | 80.8% | 57.5% | 10.84% |
| 21 | gated | 73 | 0.237 | 1.06 | 80.8% | 57.5% | 10.61% |
| 21 | hedge_1m | 73 | 0.239 | 1.06 | 79.5% | 57.5% | 10.59% |
| 21 | resid_v3_all_d0.25 | 73 | 0.239 | 1.06 | 79.5% | 58.9% | 10.95% |
| 21 | resid_cbreadth_d0.5 | 73 | 0.241 | 1.06 | 80.8% | 57.5% | 11.01% |
| 21 | resid_stock_d0.5 | 73 | 0.241 | 1.05 | 84.9% | 54.8% | 11.13% |
| 21 | resid_all_new_d0.25 | 73 | 0.242 | 1.06 | 80.8% | 54.8% | 10.79% |
| 21 | bma_v3 | 73 | 0.243 | 1.05 | 84.9% | 58.9% | 10.96% |
| 21 | ens_v3_broad | 73 | 0.243 | 1.05 | 84.9% | 56.2% | 11.07% |
| 21 | ens_v3 | 73 | 0.246 | 1.07 | 86.3% | 56.2% | 11.68% |
| 21 | ens_resid | 73 | 0.248 | 1.07 | 86.3% | 54.8% | 11.47% |
| 63 | resid_alt_all_d0.25 | 32 | 0.217 | 1.92 | 87.5% | 53.1% | 21.94% |
| 63 | ens_resid | 32 | 0.218 | 1.98 | 87.5% | 46.9% | 21.37% |
| 63 | resid_v3_all_d0.25 | 32 | 0.218 | 1.96 | 87.5% | 50.0% | 21.66% |
| 63 | ens_v3 | 32 | 0.218 | 1.97 | 87.5% | 46.9% | 21.29% |
| 63 | resid_stock_d0.5 | 32 | 0.219 | 1.97 | 87.5% | 46.9% | 21.41% |
| 63 | ens_v3_broad | 32 | 0.219 | 1.99 | 87.5% | 46.9% | 21.47% |
| 63 | resid_cbreadth_d0.5 | 32 | 0.223 | 1.98 | 90.6% | 46.9% | 22.11% |
| 63 | resid_all_new_d0.25 | 32 | 0.224 | 2.00 | 87.5% | 46.9% | 21.79% |
| 63 | bma_v3 | 36 | 0.227 | 1.93 | 86.1% | 47.2% | 20.85% |
| 63 | hedge_1m | 36 | 0.231 | 1.93 | 88.9% | 50.0% | 20.94% |
| 63 | gated | 36 | 0.232 | 1.96 | 86.1% | 52.8% | 21.22% |

## Notes

- All models are causal walk-forward: training rows must have ended on or before the origin; stock aggregate uncertainty uses only prior ended stock forecasts; BMA weights use only prior ended forecasts.
- Stock forecast panel: top-15 free-float weighted current constituents (full-current coverage ~66% of index weight; early origins have fewer eligible names) forecast with batched Kronos at every origin; point-in-time membership is reconstructed from the index replacement table.
- Free-float share counts are the latest Yahoo snapshot; historical weights use historical prices × latest shares (approximation to official Nifty weights; no lookahead in prices).
- India 10Y G-sec daily history was not available from a free reliable endpoint in this environment; US yield-curve, US/India VIX, EM/Asia, copper/gold, ETF turnover and stock F&O breadth are used instead.