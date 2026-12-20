"""Feature engineering for the improved Nifty forecast ensemble.

Combines:
* technical indicators on Nifty 50,
* global macro / cross-asset features (VIX, S&P 500, Nasdaq, USD/INR, crude,
  gold, US 10Y, DXY),
* Indian sector-index features (Bank Nifty, Nifty IT, Auto, FMCG, Pharma,
  Metal, Realty, Energy) including relative strength and sector breadth,
* lagged news sentiment / attention / event features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import IMPROVED_DIR
from .breadth import BREADTH_FEATURES, BREADTH_PATH, build_breadth_features
from .data import (
    BASE_START,
    build_macro_data,
    build_sector_data,
    load_nifty_daily,
)
from .derivatives import (
    DERIV_FEATURES_PATH,
    FLOW_FEATURES,
    FLOW_FEATURES_PATH,
    OPTION_FEATURES,
    PARTICIPANT_FEATURES,
    POI_FEATURES_PATH,
)
from .news import NEWS_DAILY_PATH, align_news_to_trading_days
from .alt_data import (
    ALT_FEATURES,
    ALT_FEATURES_PATH,
    ALT_MACRO_FEATURES,
    ETF_FEATURES,
    NEWS2_FEATURES,
    OPTION2_FEATURES,
    STOCK_DERIV_FEATURES,
)
from .constituents import CONSTITUENT_FEATURES
from .llm_sentiment import LLM_DAILY_PATH, LLM_FEATURES

EPS = 1e-9

TECH_FEATURES = [
    "trend_dist", "golden", "sma50_slope", "vol21", "vol_ratio",
    "mom21_z", "mom63_z", "rsi_c", "atr_pct", "ret252",
]

MACRO_FEATURES = [
    "vix", "vix_pct", "vix_chg5", "vix_chg1", "spx_ret21", "nasdaq_ret21",
    "spx_ret5", "nasdaq_ret5", "usdinr_ret21", "usdinr_ret5",
    "crude_ret21", "crude_ret5", "gold_ret21", "us10y_chg21",
    "dxy_ret21", "dxy_ret5",
]

SECTOR_FEATURES = [
    "bank_rs21", "it_rs21", "auto_rs21", "metal_rs21", "fmcg_rs21",
    "bank_mom21", "it_mom21", "sector_breadth_21", "sector_breadth_50dma",
    "sector_dispersion_21",
]

NEWS_FEATURES = [
    "news_sent", "news_sent_3d", "news_sent_5d", "news_sent_chg5",
    "news_count_rel", "news_net_hits", "news_pos_ratio",
    "ev_rate_cut", "ev_rate_hike", "ev_inflation_up", "ev_inflation_down",
    "ev_earnings_up", "ev_earnings_down", "ev_global_risk",
]

# Derivatives/positioning/flow/breadth features added in v2
DERIV_FEATURES = OPTION_FEATURES + PARTICIPANT_FEATURES

# Legacy feature set used in the original overlay ridge stack.
LEGACY_RIDGE_FEATURES = [
    "trend_dist", "golden", "mom21_z", "mom63_z", "vol_ratio",
    "rsi_c", "atr_pct", "vix_pct", "vix_chg5", "spx_ret21",
    "usdinr_ret21", "crude_ret21", "bank_rs21", "h",
]

NEWS_FILL = {
    "news_sent": 0.0, "news_sent_3d": 0.0, "news_sent_5d": 0.0,
    "news_sent_chg5": 0.0, "news_count_rel": 1.0, "news_net_hits": 0.0,
    "news_pos_ratio": 0.5,
}


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / (loss + EPS))


def _atr_pct(df: pd.DataFrame, window: int = 14) -> pd.Series:
    close, high, low = df["close"], df["high"], df["low"]
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window).mean() / close


def load_market_bundle(extended: bool = False) -> dict:
    """Load all cached market data aligned to the Nifty calendar."""
    nifty = load_nifty_daily(extended=extended)
    sectors = build_sector_data()
    sectors = {k: v.reindex(nifty.index).ffill() for k, v in sectors.items()}
    macro = build_macro_data().reindex(nifty.index).ffill()
    return {"nifty": nifty, "sectors": sectors, "macro": macro}


def build_feature_frame(bundle: dict, news_daily: pd.DataFrame | None = None,
                        news_lag: int = 1,
                        derivatives: pd.DataFrame | None = None,
                        participant: pd.DataFrame | None = None,
                        flow: pd.DataFrame | None = None,
                        breadth: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the daily feature matrix aligned to Nifty trading days.

    All features use information known at the close of each date (news is
    shifted by one trading day by default; foreign cash-flow series are also
    lagged one trading day; exchange EOD bhavcopy/participant OI are treated
    as available after the close for the next session).
    """
    nifty = bundle["nifty"]
    sectors = bundle["sectors"]
    macro = bundle["macro"].reindex(nifty.index).ffill()
    close, high, low = nifty["close"], nifty["high"], nifty["low"]
    ret = close.pct_change()

    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    vol21 = ret.rolling(21).std()
    vol_med = vol21.rolling(252, min_periods=60).median()
    features = pd.DataFrame(index=nifty.index)

    features["trend_dist"] = close / sma200 - 1
    features["golden"] = sma50 / sma200 - 1
    features["sma50_slope"] = sma50.pct_change(20)
    features["sma200"] = sma200
    features["vol21"] = vol21
    features["vol_ratio"] = vol21 / vol_med
    features["mom21_z"] = close.pct_change(21) / (vol21 * np.sqrt(21) + EPS)
    features["mom63_z"] = close.pct_change(63) / (vol21 * np.sqrt(63) + EPS)
    features["rsi_c"] = (_rsi(close) - 50) / 50
    features["atr_pct"] = _atr_pct(nifty)
    features["ret252"] = close.pct_change(252) / 252

    # ------------------------------------------------------------ macro
    # US/global markets close after the Indian close, so their close dated t
    # is only known at the next Indian session.  Shift them by one trading day
    # to keep the feature matrix strictly causal.
    us_series = [c for c in ["spx", "nasdaq", "dxy", "us10y", "gold", "crude"]
                 if c in macro.columns]
    macro_causal = macro.copy()
    if us_series:
        macro_causal[us_series] = macro[us_series].shift(1)

    if "vix" in macro_causal.columns:
        features["vix"] = macro_causal["vix"]
        features["vix_chg5"] = macro_causal["vix"].pct_change(5)
        features["vix_chg1"] = macro_causal["vix"].pct_change(1)
        features["vix_pct"] = macro_causal["vix"].rolling(252, min_periods=60).apply(
            lambda x: float((x[-1] > x[:-1]).mean()), raw=True)
    for col, name, win in [
        ("spx", "spx_ret21", 21), ("spx", "spx_ret5", 5),
        ("nasdaq", "nasdaq_ret21", 21), ("nasdaq", "nasdaq_ret5", 5),
        ("usdinr", "usdinr_ret21", 21), ("usdinr", "usdinr_ret5", 5),
        ("crude", "crude_ret21", 21), ("crude", "crude_ret5", 5),
        ("gold", "gold_ret21", 21), ("dxy", "dxy_ret21", 21), ("dxy", "dxy_ret5", 5),
    ]:
        if col in macro_causal.columns:
            features[name] = macro_causal[col].pct_change(win)
    if "us10y" in macro_causal.columns:
        features["us10y_chg21"] = macro_causal["us10y"].diff(21)

    # ------------------------------------------------------------ sectors
    nifty_ret21 = close.pct_change(21)
    breadth_21 = []
    breadth_50 = []
    mom21_list = []
    for name, sdf in sectors.items():
        if sdf is None or sdf["close"].dropna().empty:
            continue
        sc = sdf["close"]
        mom21 = sc.pct_change(21)
        sma50_s = sc.rolling(50).mean()
        breadth_21.append((mom21 > 0).astype(float).where(mom21.notna()))
        breadth_50.append((sc > sma50_s).astype(float).where(sma50_s.notna()))
        mom21_list.append(mom21.rename(name))
        if name in ("banknifty", "niftyit", "auto", "metal", "fmcg"):
            short = {"banknifty": "bank", "niftyit": "it", "auto": "auto",
                     "metal": "metal", "fmcg": "fmcg"}[name]
            features[f"{short}_rs21"] = mom21 - nifty_ret21
            features[f"{short}_mom21"] = mom21
    if breadth_21:
        b21 = pd.concat(breadth_21, axis=1)
        b50 = pd.concat(breadth_50, axis=1)
        features["sector_breadth_21"] = b21.mean(axis=1, skipna=True)
        features["sector_breadth_50dma"] = b50.mean(axis=1, skipna=True)
    if mom21_list:
        all_mom = pd.concat(mom21_list, axis=1)
        features["sector_dispersion_21"] = all_mom.std(axis=1, skipna=True)

    # ------------------------------------------------------------ news
    if news_daily is None and NEWS_DAILY_PATH.exists():
        news_daily = pd.read_csv(NEWS_DAILY_PATH, index_col=0, parse_dates=True)
    if news_daily is not None and not news_daily.empty:
        aligned = align_news_to_trading_days(news_daily, nifty.index, lag_days=news_lag)
        for col in NEWS_FEATURES:
            src = col
            if col.startswith("ev_") and src in aligned.columns:
                # event tags in news_daily are already prefixed ev_<tag>
                features[col] = aligned[src].astype(float).fillna(0.0)
            elif src in aligned.columns:
                features[col] = aligned[src].astype(float)
    for col in NEWS_FEATURES:
        if col not in features.columns:
            features[col] = NEWS_FILL.get(col, 0.0)

    # LLM-scored news features (history scored point-in-time; lagged like lexicon)
    if LLM_DAILY_PATH.exists():
        try:
            ld = pd.read_csv(LLM_DAILY_PATH, index_col=0, parse_dates=True)
            aligned_llm = align_news_to_trading_days(ld, nifty.index, lag_days=news_lag)
            for col in LLM_FEATURES:
                if col in aligned_llm.columns:
                    features[col] = aligned_llm[col].astype(float)
        except Exception:
            pass
    for col in LLM_FEATURES:
        if col not in features.columns:
            features[col] = 0.0

    blocks = []

    # ------------------------------------------------- breadth
    if breadth is None and BREADTH_PATH.exists():
        breadth = pd.read_csv(BREADTH_PATH, index_col=0, parse_dates=True)
    if breadth is not None and not breadth.empty:
        b = breadth.reindex(nifty.index).ffill()
        cols = [c for c in BREADTH_FEATURES if c in b.columns]
        if cols:
            blocks.append(b[cols].astype(float))
    for col in BREADTH_FEATURES:
        if col not in features.columns and not any(col in blk.columns for blk in blocks):
            features[col] = 0.0

    # ------------------------------------------------- derivatives / options
    if derivatives is None and DERIV_FEATURES_PATH.exists():
        derivatives = pd.read_csv(DERIV_FEATURES_PATH, index_col=0, parse_dates=True)
    if derivatives is not None and not derivatives.empty:
        d_al = derivatives.reindex(nifty.index)
        cols = [c for c in OPTION_FEATURES if c in d_al.columns]
        if cols:
            blocks.append(d_al[cols].astype(float))
    for col in OPTION_FEATURES:
        if col not in features.columns and not any(col in blk.columns for blk in blocks):
            features[col] = 0.0

    # ------------------------------------------------- participant-wise OI
    if participant is None and POI_FEATURES_PATH.exists():
        participant = pd.read_csv(POI_FEATURES_PATH, index_col=0, parse_dates=True)
    if participant is not None and not participant.empty:
        p_al = participant.reindex(nifty.index)
        cols = [c for c in PARTICIPANT_FEATURES if c in p_al.columns]
        if cols:
            blocks.append(p_al[cols].astype(float))
    for col in PARTICIPANT_FEATURES:
        if col not in features.columns and not any(col in blk.columns for blk in blocks):
            features[col] = 0.0

    # ------------------------------------------------- cash flows (lag 1 day)
    if flow is None and FLOW_FEATURES_PATH.exists():
        flow = pd.read_csv(FLOW_FEATURES_PATH, index_col=0, parse_dates=True)
    if flow is not None and not flow.empty:
        f_al = flow.reindex(nifty.index.union(flow.index)).sort_index().ffill()
        f_al = f_al.reindex(nifty.index).shift(1)
        cols = [c for c in FLOW_FEATURES if c in f_al.columns]
        if cols:
            blocks.append(f_al[cols].astype(float))
    for col in FLOW_FEATURES:
        if col not in features.columns and not any(col in blk.columns for blk in blocks):
            features[col] = 0.0

    if blocks:
        features = pd.concat([features] + blocks, axis=1)
        features = features.loc[:, ~features.columns.duplicated()]

    # ------------------------------------------------- phase-3 orthogonal features
    alt = None
    if ALT_FEATURES_PATH.exists():
        try:
            alt = pd.read_csv(ALT_FEATURES_PATH, index_col=0, parse_dates=True)
            alt = alt.reindex(features.index.union(alt.index)).sort_index()
            alt = alt.ffill(limit=5).reindex(features.index)
            alt = alt[[c for c in ALT_FEATURES if c in alt.columns]]
            features = pd.concat([features, alt], axis=1)
            features = features.loc[:, ~features.columns.duplicated()]
        except Exception:
            alt = None
    for col in ALT_FEATURES:
        if col not in features.columns:
            features[col] = 0.0

    # Fill remaining NaNs with sensible defaults
    defaults = {
        "vix_pct": 0.5, "vol_ratio": 1.0, "rsi_c": 0.0, "atr_pct": 0.01,
        "sector_breadth_21": 0.5, "sector_breadth_50dma": 0.5,
        "sector_dispersion_21": 0.0,
        "opt_pcr_oi_near": 1.0, "opt_pcr_oi_all": 1.0,
        "opt_iv_skew": 0.0, "opt_iv_term": 0.0,
    }
    features = features.fillna(defaults).fillna(0.0)
    return features


def feature_columns(groups: list[str]) -> list[str]:
    """Return ordered feature column names for named groups."""
    mapping = {
        "tech": TECH_FEATURES,
        "macro": MACRO_FEATURES,
        "sector": SECTOR_FEATURES,
        "news": NEWS_FEATURES,
        "llm": LLM_FEATURES,
        "legacy": LEGACY_RIDGE_FEATURES,
        "breadth": BREADTH_FEATURES,
        "options": OPTION_FEATURES,
        "participant": PARTICIPANT_FEATURES,
        "flow": FLOW_FEATURES,
        "deriv": DERIV_FEATURES,
        "alt_macro": ALT_MACRO_FEATURES,
        "etf": ETF_FEATURES,
        "stockderiv": STOCK_DERIV_FEATURES,
        "opt2": OPTION2_FEATURES,
        "news2": NEWS2_FEATURES,
        "cbreadth": CONSTITUENT_FEATURES,
        "alt": ALT_FEATURES,
    }
    cols: list[str] = []
    for g in groups:
        for c in mapping.get(g, [g]):
            if c not in cols:
                cols.append(c)
    return cols
