"""Market breadth features from Nifty 50 constituents and midcap index.

Uses daily adjusted closes from Yahoo Finance.  Current Nifty 50 membership is
used as a proxy for historical membership (minor survivorship bias; noted in
the report).  Features are all causal rolling/backward-looking measures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from . import IMPROVED_DIR

CLOSE_CACHE = IMPROVED_DIR / "nifty50_constituents_close.csv"
BREADTH_PATH = IMPROVED_DIR / "breadth_features.csv"

NIFTY50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS",
    "KOTAKBANK.NS", "AXISBANK.NS", "BAJFINANCE.NS", "ASIANPAINT.NS",
    "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS",
    "NESTLEIND.NS", "ONGC.NS", "NTPC.NS", "POWERGRID.NS", "M&M.NS",
    "TATAMOTORS.NS", "TATASTEEL.NS", "JSWSTEEL.NS", "ADANIENT.NS",
    "ADANIPORTS.NS", "COALINDIA.NS", "HCLTECH.NS", "TECHM.NS", "GRASIM.NS",
    "HINDALCO.NS", "INDUSINDBK.NS", "EICHERMOT.NS", "BAJAJFINSV.NS",
    "BAJAJ-AUTO.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "BRITANNIA.NS",
    "HEROMOTOCO.NS", "APOLLOHOSP.NS", "TATACONSUM.NS", "SBILIFE.NS",
    "HDFCLIFE.NS", "SHRIRAMFIN.NS", "TRENT.NS", "BEL.NS",
]

BREADTH_FEATURES = [
    "breadth_pct_adv", "breadth_net_adv_dec", "breadth_net_adv_5d",
    "breadth_pct_above_20dma", "breadth_pct_above_50dma",
    "breadth_pct_above_200dma", "breadth_above_50_chg5",
    "breadth_above_50_chg21", "breadth_above_200_chg21",
    "breadth_new_high_low_net", "breadth_eq_mom21", "breadth_eq_mom63",
    "breadth_dispersion21", "breadth_ad_line_chg21",
    "midcap_rs21", "midcap_rs63",
]


def _download_closes(refresh: bool = False) -> pd.DataFrame:
    IMPROVED_DIR.mkdir(parents=True, exist_ok=True)
    if CLOSE_CACHE.exists() and not refresh:
        return pd.read_csv(CLOSE_CACHE, index_col=0, parse_dates=True)
    raw = yf.download(NIFTY50_TICKERS, start="2007-01-01", end=None,
                      auto_adjust=True, progress=False, threads=True)
    if isinstance(raw.columns, pd.MultiIndex):
        cols = raw.columns
        if "Close" in cols.get_level_values(0):
            close = raw["Close"]
        elif "Close" in cols.get_level_values(1):
            close = raw.xs("Close", axis=1, level=1)
        else:
            close = raw.iloc[:, :0]
    else:
        close = raw[["Close"]] if "Close" in raw.columns else raw
    close = close.dropna(axis=1, how="all").sort_index()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.index.name = "timestamps"
    close.to_csv(CLOSE_CACHE)
    return close


def build_breadth_features(nifty_close: pd.Series, refresh: bool = False) -> pd.DataFrame:
    """Build daily breadth features aligned to the Nifty trading calendar."""
    if BREADTH_PATH.exists() and not refresh:
        cached = pd.read_csv(BREADTH_PATH, index_col=0, parse_dates=True)
        return cached
    close = _download_closes(refresh=refresh)
    close = close.reindex(nifty_close.index).ffill()
    ret = close.pct_change(fill_method=None)
    valid = ret.notna().sum(axis=1)
    adv = (ret > 0).sum(axis=1)
    dec = (ret < 0).sum(axis=1)
    denom = valid.replace(0, np.nan)

    f = pd.DataFrame(index=nifty_close.index)
    f["breadth_pct_adv"] = adv / denom
    f["breadth_net_adv_dec"] = (adv - dec) / denom
    f["breadth_net_adv_5d"] = f["breadth_net_adv_dec"].rolling(5, min_periods=3).mean()

    for w in (20, 50, 200):
        sma = close.rolling(w).mean()
        pct = (close > sma).where(sma.notna()).mean(axis=1)
        # require enough stocks
        cnt = sma.notna().sum(axis=1)
        f[f"breadth_pct_above_{w}dma"] = pct.where(cnt >= 20)
    f["breadth_above_50_chg5"] = f["breadth_pct_above_50dma"].diff(5)
    f["breadth_above_50_chg21"] = f["breadth_pct_above_50dma"].diff(21)
    f["breadth_above_200_chg21"] = f["breadth_pct_above_200dma"].diff(21)

    hi = (close >= close.rolling(252, min_periods=200).max()).where(close.notna())
    lo = (close <= close.rolling(252, min_periods=200).min()).where(close.notna())
    # count only where rolling history exists
    hist_ok = close.rolling(252, min_periods=200).max().notna()
    nh = (hi.fillna(False) & hist_ok).sum(axis=1)
    nl = (lo.fillna(False) & hist_ok).sum(axis=1)
    f["breadth_new_high_low_net"] = (nh - nl) / denom

    mom21 = close / close.shift(21) - 1.0
    mom63 = close / close.shift(63) - 1.0
    f["breadth_eq_mom21"] = mom21.mean(axis=1)
    f["breadth_eq_mom63"] = mom63.mean(axis=1)
    f["breadth_dispersion21"] = mom21.std(axis=1)
    ad_line = (adv - dec).fillna(0.0).cumsum()
    f["breadth_ad_line_chg21"] = ad_line.diff(21) / denom

    # Midcap 50 relative strength
    try:
        mid = yf.download("^NSEMDCP50", start="2007-01-01", end=None,
                          auto_adjust=True, progress=False, threads=False)
        if isinstance(mid.columns, pd.MultiIndex):
            mid.columns = mid.columns.get_level_values(0)
        mid_close = mid["Close"].dropna()
        mid_close.index = pd.DatetimeIndex(mid_close.index).tz_localize(None).normalize()
        mid_close = mid_close.reindex(nifty_close.index).ffill()
        f["midcap_rs21"] = mid_close.pct_change(21) - nifty_close.pct_change(21)
        f["midcap_rs63"] = mid_close.pct_change(63) - nifty_close.pct_change(63)
    except Exception:
        f["midcap_rs21"] = np.nan
        f["midcap_rs63"] = np.nan

    f = f.replace([np.inf, -np.inf], np.nan)
    f.index.name = "timestamps"
    f.to_csv(BREADTH_PATH)
    return f
