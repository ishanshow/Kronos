"""Market data acquisition and caching for the improved Nifty pipeline.

Fetches Indian sector indices, global macro instruments and a traded-volume
proxy, and repairs the zero-volume problem in the Yahoo Nifty 50 history.

The base Nifty 50 CSV (``nifty_analysis/nifty50_2007_2026.csv``) contains
``volume == 0`` and ``amount == 0`` for every bar before 2013-01-21 (1,333 of
4,719 rows, all of 2007-2012).  Kronos expects a meaningful volume/amount
channel, so zero-filled contexts are out-of-distribution for the model.  This
module builds a traded-volume proxy (NIFTYBEES ETF volume, extended backwards
with a basket of Nifty heavyweights) and scales it into the Nifty volume range.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from . import ANALYSIS_DIR, IMPROVED_DIR

BASE_NIFTY_PATH = ANALYSIS_DIR / "nifty50_2007_2026.csv"
BASE_START = "2007-09-17"

SECTOR_TICKERS = {
    "banknifty": "^NSEBANK",
    "niftyit": "^CNXIT",
    "auto": "^CNXAUTO",
    "fmcg": "^CNXFMCG",
    "pharma": "^CNXPHARMA",
    "metal": "^CNXMETAL",
    "realty": "^CNXREALTY",
    "energy": "^CNXENERGY",
}

MACRO_TICKERS = {
    "vix": "^INDIAVIX",
    "spx": "^GSPC",
    "nasdaq": "^IXIC",
    "usdinr": "INR=X",
    "crude": "CL=F",
    "gold": "GC=F",
    "us10y": "^TNX",
    "dxy": "DX-Y.NYB",
}

# Liquid Nifty heavyweights used to approximate traded volume before the
# NIFTYBEES ETF history begins (2009-01-02).
HEAVYWEIGHTS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "LT.NS", "SBIN.NS", "BHARTIARTL.NS",
]

PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]


def _ensure_dirs() -> None:
    (IMPROVED_DIR / "sector_ohlcv").mkdir(parents=True, exist_ok=True)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance may return (price, ticker) or (ticker, price)
        if df.columns.nlevels == 2:
            lvl0 = df.columns.get_level_values(0)
            lvl1 = df.columns.get_level_values(1)
            if any(str(x).lower() in {"open", "high", "low", "close", "volume", "adj close"}
                   for x in lvl0):
                df = df.copy()
                df.columns = lvl0
            else:
                df = df.copy()
                df.columns = lvl1
    return df


def _download_raw(ticker: str, start: str = "2007-01-01", end: str | None = None,
                  max_retries: int = 3) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            raw = yf.download(
                ticker, start=start, end=end, auto_adjust=False,
                progress=False, threads=False,
            )
            if raw is not None and len(raw):
                raw = _flatten_columns(raw)
                raw = raw.rename(columns=str.lower)
                idx = pd.DatetimeIndex(raw.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                raw.index = idx.normalize()
                raw = raw[~raw.index.duplicated(keep="last")].sort_index()
                return raw
        except Exception as exc:  # pragma: no cover - network dependent
            last_err = exc
        time.sleep(1.5 * (attempt + 1))
    if last_err is not None:
        raise RuntimeError(f"Failed to download {ticker}: {last_err}") from last_err
    return pd.DataFrame()


def download_ohlcv(ticker: str, start: str = "2007-01-01",
                   end: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV bars and add an ``amount`` column."""
    raw = _download_raw(ticker, start=start, end=end)
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in raw.columns]
    df = raw[cols].copy()
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["close"])
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["volume"] = df["volume"].fillna(0.0)
    df["amount"] = df["close"] * df["volume"]
    df.index.name = "timestamps"
    return df


def download_close(ticker: str, start: str = "2007-01-01",
                  end: str | None = None) -> pd.Series:
    raw = _download_raw(ticker, start=start, end=end)
    s = pd.to_numeric(raw["close"], errors="coerce").dropna()
    s.name = ticker
    s.index.name = "timestamps"
    return s


def _basket_volume(index: pd.DatetimeIndex, start: str = "2007-01-01") -> pd.Series:
    """Total traded volume of a basket of Nifty heavyweights."""
    cache = IMPROVED_DIR / "heavyweight_volume.csv"
    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        return df.reindex(index).ffill().sum(axis=1, min_count=1)
    frames = {}
    for ticker in HEAVYWEIGHTS:
        try:
            d = download_ohlcv(ticker, start=start)
            frames[ticker] = d["volume"]
        except Exception as exc:  # pragma: no cover
            print(f"  warning: could not fetch volume for {ticker}: {exc}")
    df = pd.concat(frames, axis=1).sort_index()
    _ensure_dirs()
    df.to_csv(cache)
    return df.reindex(index).ffill().sum(axis=1, min_count=1)


def build_volume_proxy(index: pd.DatetimeIndex, refresh: bool = False) -> pd.Series:
    """Traded-volume activity proxy aligned to ``index``.

    Uses NIFTYBEES.NS volume where available and a heavyweight basket for the
    earlier 2007-2008 period, rescaled to a consistent level.
    """
    cache = IMPROVED_DIR / "volume_proxy_raw.csv"
    if cache.exists() and not refresh:
        raw = pd.read_csv(cache, index_col=0, parse_dates=True)["volume"]
    else:
        etf = download_ohlcv("NIFTYBEES.NS", start="2007-01-01")["volume"]
        etf = etf.replace(0, np.nan)
        basket = _basket_volume(index)
        basket = basket.replace(0, np.nan)
        overlap = etf.dropna().index.intersection(basket.dropna().index)
        if len(overlap):
            ratio = float((etf.loc[overlap].median()) / (basket.loc[overlap].median() + 1e-9))
        else:
            ratio = 1.0
        combined = etf.copy()
        basket_scaled = basket * ratio
        combined = combined.reindex(combined.index.union(basket_scaled.index)).sort_index()
        combined = combined.fillna(basket_scaled)
        combined.name = "volume"
        _ensure_dirs()
        combined.to_frame().to_csv(cache)
        raw = combined

    proxy = raw.reindex(index).ffill().bfill()
    return proxy


def fix_volume(df: pd.DataFrame, proxy: pd.Series | None = None) -> tuple[pd.DataFrame, int]:
    """Replace zero-volume bars with a scaled traded-volume proxy.

    The proxy is scaled by the median ratio between real Nifty volume and the
    proxy over dates where Nifty volume is non-zero, so that the boundary
    between real and synthetic volume is seamless.  Returns the repaired frame
    and the number of repaired rows.
    """
    out = df.copy()
    out["volume"] = out["volume"].astype(float)
    out["amount"] = out["amount"].astype(float)
    if proxy is None:
        proxy = build_volume_proxy(out.index)
    proxy = proxy.reindex(out.index).ffill().bfill()
    missing = out["volume"] <= 0
    n_fixed = int(missing.sum())
    if n_fixed == 0:
        return out, 0

    real = out.loc[~missing, "volume"]
    common = real.index.intersection(proxy.dropna().index)
    if len(common) >= 20:
        scale = float(np.median(real.loc[common].to_numpy() /
                                (proxy.loc[common].to_numpy() + 1e-9)))
    else:
        scale = 1.0
    fill_values = (proxy.loc[missing] * scale).clip(lower=1.0)
    out.loc[missing, "volume"] = fill_values
    out.loc[missing, "amount"] = out.loc[missing, "close"] * out.loc[missing, "volume"]
    return out, n_fixed


def load_nifty_daily(extended: bool = False, refresh: bool = False,
                     repair_volume: bool = True) -> pd.DataFrame:
    """Load Nifty 50 daily OHLCV bars.

    ``extended=False`` returns the exact 2007-09-17..2026-12-11 calendar used
    by the original study (volume repaired).  ``extended=True`` downloads the
    latest bars from Yahoo Finance and caches them.
    """
    _ensure_dirs()
    cache = IMPROVED_DIR / "nifty_daily_extended.csv"
    if extended:
        if cache.exists() and not refresh:
            df = pd.read_csv(cache, index_col=0, parse_dates=True)
        else:
            df = download_ohlcv("^NSEI", start=BASE_START)
            df.to_csv(cache)
    else:
        df = pd.read_csv(BASE_NIFTY_PATH, index_col=0, parse_dates=True)
        df.index.name = "timestamps"
    df.index.name = "timestamps"
    if repair_volume:
        proxy = build_volume_proxy(df.index, refresh=refresh)
        df, n_fixed = fix_volume(df, proxy)
    return df


def build_sector_data(refresh: bool = False, start: str = BASE_START) -> dict[str, pd.DataFrame]:
    """Download and cache daily OHLCV for Indian sector indices (volume repaired)."""
    _ensure_dirs()
    out: dict[str, pd.DataFrame] = {}
    for name, ticker in SECTOR_TICKERS.items():
        path = IMPROVED_DIR / "sector_ohlcv" / f"{name}.csv"
        if path.exists() and not refresh:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            df = download_ohlcv(ticker, start="2007-01-01")
            df = df.loc[df.index >= pd.Timestamp(start)]
            df.to_csv(path)
        df.index.name = "timestamps"
        proxy = build_volume_proxy(df.index, refresh=False)
        df, n_fixed = fix_volume(df, proxy)
        out[name] = df
    return out


def build_macro_data(refresh: bool = False) -> pd.DataFrame:
    """Download and cache close prices for macro / global instruments."""
    _ensure_dirs()
    path = IMPROVED_DIR / "macro_closes.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    frames = {}
    for name, ticker in MACRO_TICKERS.items():
        try:
            s = download_close(ticker, start="2007-01-01")
            frames[name] = s
        except Exception as exc:  # pragma: no cover
            print(f"  warning: could not fetch {ticker}: {exc}")
    macro = pd.concat(frames, axis=1).sort_index()
    macro.index.name = "timestamps"
    macro.to_csv(path)
    return macro


def ensure_all_data(refresh: bool = False) -> None:
    """Populate all cached market/sector/macro datasets."""
    print("Preparing Nifty daily data (with volume repair)...", flush=True)
    nifty = load_nifty_daily(extended=False, refresh=False)
    n_zero = int((nifty["volume"] <= 0).sum())
    print(f"  Nifty rows={len(nifty)}, remaining zero-volume rows={n_zero}", flush=True)

    print("Preparing sector index data...", flush=True)
    sectors = build_sector_data(refresh=refresh)
    for name, df in sectors.items():
        print(f"  {name:10s} rows={len(df):5d} {df.index.min().date()} -> {df.index.max().date()}", flush=True)

    print("Preparing macro data...", flush=True)
    macro = build_macro_data(refresh=refresh)
    print(f"  macro rows={len(macro)} cols={list(macro.columns)}", flush=True)

    # Save a compact aligned snapshot for inspection / reports.
    snap = IMPROVED_DIR / "data_summary.csv"
    rows = []
    for name, df in {"nifty": nifty, **sectors}.items():
        rows.append({
            "dataset": name,
            "rows": len(df),
            "start": str(df.index.min().date()),
            "end": str(df.index.max().date()),
            "zero_volume": int((df["volume"] <= 0).sum()),
        })
    pd.DataFrame(rows).to_csv(snap, index=False)
    print(f"Saved data summary to {snap.resolve()}", flush=True)


if __name__ == "__main__":
    ensure_all_data(refresh=False)
