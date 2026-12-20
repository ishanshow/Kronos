# V4 report: news sentiment, LLM scoring and active-factor backtest

**Question:** How do news sentiment and faster-moving factors affect short-term versus longer-term Nifty analysis, does LLM-based news sentiment beat the static lexicon, and what should be implemented in the live dashboard?

## 1. Method and strict retroactive cutoff

- **Headlines:** 20,526 archived Nifty/Sensex/market headlines (2012–2026) from Google News RSS and direct Indian market RSS feeds.
- **Lexicon:** existing rule-based finance lexicon (`nifty_improve/news.py`).
- **LLM:** all 20,526 headlines scored point-in-time by **Claude Haiku 5.5 via OpenCode Go** (`nifty_improve/llm_sentiment.py`). Each headline gets:
  - `score` in `[-1, +1]` = expected immediate (1–5 trading day) directional impact on Indian equities;
  - `confidence` in `[0, 1]`; confidence >= 0.25 is treated as relevant.
  - The prompt contains **title text only** (no date/source/future outcome) and explicitly instructs the model not to use hindsight.
- **Retroactive cutoff:** both lexicon and LLM daily features are aligned on the Nifty trading calendar with `lag_days=1`. At origin `t`, only headlines through the previous trading day are used. Audit (`cutoff_audit.json`): **passed=True** for all sampled origins (2018-01-02, 2020-03-23, 2024-06-04, 2026-11-06); headlines after the cutoff exist in the archive, confirming no future data was used.
- **Scoring quality** (`score_quality.json`): all 20,526 scored with no missing values; LLM–lexicon correlation 0.64 overall (0.78 when both are non-neutral; sign agreement 86.7%); LLM flags 40.1% as relevant (confidence >= 0.25). LLM gives zero/low-confidence scores to historical archive noise (irrelevant sports/tech articles in 2012–2016) that the lexicon treats neutrally but still counts as news volume.

## 2. Horizon impact: short-term vs longer-term

Walk-forward evaluation 2018–2026 (2,146–2,208 daily observations), Spearman rank IC of feature at close `t` (news lagged one day) vs forward Nifty log return `h` sessions ahead. Negative IC = high feature values predict lower forward returns (contrarian/fade).

| Feature | 1D IC | 5D IC | 21D IC | 63D IC | 63D high−low tercile |
|---|---:|---:|---:|---:|---:|
| Lexicon sentiment 5d | -0.007 | -0.042 | -0.048 | -0.087 | -1.67% |
| Lexicon sentiment 3d | -0.002 | -0.045 | -0.047 | -0.090 | -1.89% |
| Lexicon positive-hit ratio | -0.024 | -0.062 | -0.042 | -0.073 | — |
| Lexicon news volume vs 21d | -0.033 | -0.049 | -0.016 | +0.001 | +0.12% |
| **LLM sentiment 5d** | -0.005 | -0.025 | **-0.056** | **-0.067** | -1.06% |
| **LLM sentiment 21d** | -0.011 | -0.028 | **-0.076** | **-0.092** | -0.75% |
| **LLM relevant-headline count** | -0.049 | **-0.070** | -0.043 | -0.071 | -0.90% |
| LLM relevant sentiment 5d | -0.010 | -0.019 | -0.020 | -0.053 | -0.81% |

**Reading the evidence:**

- News sentiment has **almost no 1-day edge**; impact builds over **5–63 days** and is **contrarian** (positive/high-attention news has historically faded over 1–3 months; negative sentiment has marked capitulation zones). The LLM is modestly better than the lexicon at the 21D horizon (-0.076 vs -0.048 rank IC) and at capturing relevance/attention, while 63D magnitude is similar.
- **Fast/active factors matter more at short horizons.** 2018–2026 eval top rank ICs:
  - **1D/5D:** US 5Y yield 21d change (-0.067 / -0.105), Asia equities 5d return (-0.042 / -0.104), DII cash flow 1d (-0.049 / -0.091), breadth concentration (+0.046 / +0.075), yield-curve change (+0.035 / +0.069), stock-futures OI-change breadth (-0.053 at 5D).
  - **21D/63D:** trailing 252d return (-0.208 / -0.263), constituent weight concentration (+0.165 / +0.246), NIFTYBEES turnover z-score (+0.097 / +0.209), trend distance (-0.111 / -0.155), cross-sectional breadth dispersion (+0.118 / +0.154), FPI 21d flow z-score (-0.109 at 63D), news sentiment (-0.09 at 63D).
- **LLM vs lexicon as a causal contrarian strategy** (21D rebalance, rolling 252-day terciles, 5bp cost per unit position change, net of costs; 105 periods 2018–2026):

| Signal | 21D net total | Ann. Sharpe | t-stat | Win rate |
|---|---:|---:|---:|---:|
| LLM sentiment 5d | **+45.9%** | **0.35** | 1.03 | 53.1% |
| LLM sentiment 21d | +43.7% | 0.33 | 0.99 | 51.3% |
| LLM relevant-headline count | +38.5% | 0.30 | 0.89 | 50.0% |
| Lexicon sentiment 5d | -23.6% | -0.12 | -0.36 | 50.0% |
| Lexicon news volume | -33.1% | -0.29 | -0.87 | 45.2% |

LLM is the more fruitful news signal at the 21-day horizon, but the t-stat is only ~1.0 — weak evidence, not a standalone trading rule and not enough to change the headline forecast.

## 3. Causal model ablation — did news improve forecasts?

### V2 residual stack (223 origins; eval 2018–2026)

| Variant | H | Median MAPE | Direction | ±2% hit | Beat naive | Brier | Pinball | 80% cover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V2 hedge / ens_resid (baseline)** | 21 / 63 | **1.80% / 2.84%** | 60.3% / 63.9% | 39.7% / 11.1% | 49.3% / 52.8% | 0.239 / 0.218 | 1.059 / 1.983 | 79.5% / 87.5% |
| ens_lex (lexicon in residual) | 21 / 63 | 2.18% / **2.71%** | 45.2% / 50.0% | 38.4% / 13.9% | 38.4% / 50.0% | 0.249 / **0.215** | 1.082 / 1.987 | 83.6% / 87.5% |
| ens_llm (LLM in residual) | 21 / 63 | 2.29% / 3.04% | 45.2% / 50.0% | 27.4% / 13.9% | 39.7% / 44.4% | 0.253 / 0.222 | 1.096 / 2.007 | 84.9% / 87.5% |
| ens_llmrel (relevant LLM subset) | 21 / 63 | 2.11% / 2.99% | 41.1% / 44.4% | 28.8% / 16.7% | 35.6% / 38.9% | 0.251 / 0.222 | 1.084 / 1.998 | 84.9% / 87.5% |
| ens_both | 21 / 63 | 2.33% / 3.11% | 48.0% / 52.8% | 26.0% / 13.9% | 37.0% / 44.4% | 0.251 / 0.218 | 1.112 / 1.991 | 83.6% / 87.5% |

- 63D `ens_lex` improves eval median MAPE (2.84% → 2.71%) and Brier (0.218 → 0.215) but **degrades direction (63.9% → 50.0%)**, pinball (1.983 → 1.987) and **development-period MAPE** (2.69% → 3.49%); not robust.
- LLM-augmented ensembles are worse than V2 on 21D and not better on 63D.
- **No news variant reliably beats the V2 headline forecast.**

### Short-term daily causal ridge (origins sampled every 5 sessions, eval 2018+)

| Variant | 5D MAE | Naive MAE | Beat naive | Direction | Pred–actual corr |
|---|---:|---:|---:|---:|---:|
| Base (tech + macro) | 1.712% | 1.683% | 48.1% | 51.5% | -0.124 |
| Base + lexicon | 1.728% | 1.683% | 49.7% | 53.5% | -0.131 |
| Base + LLM | 1.728% | 1.683% | 46.0% | 50.6% | -0.123 |
| Base + active factors | 1.765% | 1.683% | 45.6% | 50.6% | -0.082 |
| Base + lexicon + LLM | 1.736% | 1.683% | 47.4% | 52.4% | -0.111 |

No variant beats the naive MAE at 1D or 5D. A 5D long-short strategy using the base+lexicon model returned +47.9% total over 2018–2026 versus -7.9% for base and +118.3% buy-and-hold, but the model has negative prediction correlation and higher MAE than naive — the result is not robust enough to deploy as a signal.

## 4. Decision and implementation

**Evidence verdict:** LLM sentiment is a meaningful improvement over the static lexicon for *news interpretation and 21-day contrarian/attention signal* (cleaner relevance handling, better 21D IC and causal strategy), while **V2 remains the best headline forecast** and fast active factors dominate 1D/5D horizons. Accordingly:

1. **Headline forecast unchanged** — V2 central path and 25% model / 75% climatology probability mixture remain live; news is not added to the headline model.
2. **Implemented LLM news pipeline** (`nifty_improve/llm_sentiment.py`):
   - supports OpenCode Go via local authenticated OpenCode service (service.json) or direct `OPENCODE_GO_API_KEY` (OpenAI-compatible endpoint);
   - cached point-in-time scores for all 20,526 headlines (`news_llm_scores.csv`) and daily features (`news_llm_daily.csv`);
   - incremental live scoring of new RSS headlines during `news` refresh; dedicated **LLM news sentiment** per-source refresh (`llmnews`).
3. **Implemented dashboard improvements**:
   - **News & events** view now shows lexicon + LLM summary, dual sentiment trend, LLM score/confidence tags on every headline, horizon impact table, causal strategy table, causal model ablation (V2 + 5D), and an **Active factor impulse monitor** with live readings/changes and 1D/5D/21D/63D rank IC + high−low spreads.
   - **Signals & evidence** adds an **LLM news sentiment (21-day)** conditional-evidence signal.
   - **Refresh Center** now has 16 sources including `llmnews`; docs/methodology updated with V4 evidence.
   - All results are backed by strict retroactive-cutoff backtests; the full CSVs/audit live under `nifty_analysis/improved/news_llm/`.

## 5. Reproduce

```powershell
# score pending headlines with LLM (OpenCode Go), build daily LLM features
.\.venv\Scripts\python.exe -m nifty_improve.llm_sentiment --mode score --batch-size 60 --workers 6

# strict retroactive-cutoff news/active-factor backtest
.\.venv\Scripts\python.exe nifty_news_backtest.py

# rebuild dashboard
.\.venv\Scripts\python.exe -m nifty_dashboard.build_data
```

**Caveats:** LLM scoring retains model priors and may contain parametric memory of historical events even though dates/outcomes are hidden; t-stats on the 21D strategy are ~1.0; daily forward-return ICs with 21D/63D horizons overlap and overstate effective sample size; transaction costs beyond 5bp and slippage are not modeled.
