"""Nifty 50 constituents: point-in-time membership, OHLCV cache and weights.

Data sources
------------
* Current Nifty 50 constituents: NSE Indices / NSE archives CSV.
* Historical index replacements since 2005: Wikipedia "NIFTY 50" index changes
  table (embedded below so membership can be reconstructed offline).
* Daily adjusted OHLCV and free-float shares: Yahoo Finance.

The index membership is reconstructed exactly from the replacement table by
walking the replacements backwards from the current constituent set.  This
removes the survivorship bias of simply using today's members for historical
origins.  Free-float share counts are taken from the latest Yahoo snapshot and
applied at historical dates (prices vary historically, share counts are
constant), which is an approximation to the official Nifty free-float weights.
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from . import IMPROVED_DIR

OHLCV_DIR = IMPROVED_DIR / "constituents_ohlcv"
UNIVERSE_PATH = IMPROVED_DIR / "nifty50_universe.csv"
WEIGHTS_PATH = IMPROVED_DIR / "nifty50_weights.csv"
STOCK_BREADTH_PATH = IMPROVED_DIR / "constituent_breadth_features.csv"

CONSTITUENT_FEATURES = [
    "cbreadth_eq_vs_cap_21", "cbreadth_eq_vs_cap_63",
    "cbreadth_up_vol_ratio21", "cbreadth_vol_breakout",
    "cbreadth_cs_disp21", "cbreadth_avg_corr63",
    "cbreadth_cap_concentration", "cbreadth_top10_weight",
    "cbreadth_count", "cbreadth_eq_ret21", "cbreadth_cap_ret21",
]

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120 Safari/537.36"),
    "Accept": "text/csv,application/json,*/*",
}

NIFTY50_LIST_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv"

# Symbols that ever appeared in the Nifty 50 since 2007 and have no usable
# Yahoo Finance history (merged, delisted or suspended with stale prices).
UNAVAILABLE = {
    "RPL", "IPCL", "OBC", "STER", "CAIRN", "SATYAM", "RELCAPITAL", "IDFC",
    "JPASSOCIAT", "RANBAXY", "INFRATEL", "LTIM", "HDFC", "IBULHSGFIN",
}

# NSE symbol -> Yahoo ticker (default is SYMBOL + ".NS")
TICKER_OVERRIDES = {
    "M&M": "M&M.NS",
    "BAJAJ-AUTO": "BAJAJ-AUTO.NS",
    "TMPV": "TMPV.NS",
    "TATACONSUM": "TATACONSUM.NS",
}

# Index replacement history (effective date, excluded symbol, included symbol).
# Source: Wikipedia "NIFTY 50" index changes table; replacements since 2007-09.
HISTORICAL_CHANGES = [
    ("2007-09-24", "DABUR", "NTPC"),
    ("2007-10-05", "IPCL", "UNITECH"),
    ("2007-12-12", "HINDPETRO", "CAIRN"),
    ("2007-12-12", "MTNL", "IDEA"),
    ("2008-03-14", "BAJAJ-AUTO", "DLF"),
    ("2008-03-14", "GLAXO", "POWERGRID"),
    ("2008-09-10", "DRREDDY", "RPOWER"),
    ("2009-01-12", "SATYAM", "RELCAPITAL"),
    ("2009-03-27", "ZEEL", "AXISBANK"),
    ("2009-06-17", "RPL", "JINDALSTEL"),
    ("2009-10-20", "NATIONALUM", "IDFC"),
    ("2009-10-20", "TATACOMM", "JPASSOCIAT"),
    ("2010-04-08", "GRASIM", "KOTAKBANK"),
    ("2010-10-01", "ABB", "BAJAJ-AUTO"),
    ("2010-10-01", "IDEA", "DRREDDY"),
    ("2010-10-01", "UNITECH", "VEDL"),  # Sesa Goa, later renamed Vedanta Ltd
    ("2011-03-25", "SUZLON", "GRASIM"),
    ("2011-10-10", "RELCAPITAL", "COALINDIA"),
    ("2012-04-27", "RCOM", "ASIANPAINT"),
    ("2012-04-27", "RPOWER", "BANKBARODA"),
    ("2012-09-28", "SAIL", "LUPIN"),
    ("2012-09-28", "STER", "ULTRACEMCO"),
    ("2013-04-01", "SIEMENS", "INDUSINDBK"),
    ("2013-04-01", "WIPRO", "NMDC"),
    ("2013-09-27", "RELINFRA", "WIPRO"),
    ("2014-03-28", "JPASSOCIAT", "TECHM"),
    ("2014-03-28", "RANBAXY", "UNITDSPR"),
    ("2014-09-19", "UNITDSPR", "ZEEL"),
    ("2015-03-27", "DLF", "IDEA"),
    ("2015-03-27", "JINDALSTEL", "YESBANK"),
    ("2015-05-29", "IDFC", "BOSCHLTD"),
    ("2015-09-28", "NMDC", "ADANIPORTS"),
    ("2016-04-01", "CAIRN", "AUROPHARMA"),
    ("2016-04-01", "PNB", "INFRATEL"),
    ("2016-04-01", "VEDL", "EICHERMOT"),
    ("2017-03-31", "BHEL", "IBULHSGFIN"),
    ("2017-03-31", "IDEA", "IOC"),
    ("2017-05-26", "GRASIM", "VEDL"),
    ("2017-09-29", "ACC", "BAJFINANCE"),
    ("2017-09-29", "BANKBARODA", "HINDPETRO"),
    ("2017-09-29", "TATAPOWER", "UPL"),
    ("2018-04-02", "AMBUJACEM", "BAJAJFINSV"),
    ("2018-04-02", "AUROPHARMA", "GRASIM"),
    ("2018-04-02", "BOSCHLTD", "TITAN"),
    ("2018-09-28", "LUPIN", "JSWSTEEL"),
    ("2019-03-29", "HINDPETRO", "BRITANNIA"),
    ("2019-09-27", "IBULHSGFIN", "NESTLEIND"),
    ("2020-03-19", "YESBANK", "SHREECEM"),
    ("2020-07-31", "VEDL", "HDFCLIFE"),
    ("2020-09-25", "ZEEL", "SBILIFE"),
    ("2020-09-25", "INFRATEL", "DIVISLAB"),
    ("2021-03-31", "GAIL", "TATACONSUM"),
    ("2022-03-31", "IOC", "APOLLOHOSP"),
    ("2022-09-30", "SHREECEM", "ADANIENT"),
    ("2023-07-13", "HDFC", "LTIM"),
    ("2024-03-28", "UPL", "SHRIRAMFIN"),
    ("2024-09-30", "DIVISLAB", "BEL"),
    ("2024-09-30", "LTIM", "TRENT"),
    ("2025-03-28", "BPCL", "JIOFIN"),
    ("2025-03-28", "BRITANNIA", "ETERNAL"),
    ("2025-09-30", "HEROMOTOCO", "INDIGO"),
    ("2025-09-30", "INDUSINDBK", "MAXHEALTH"),
    ("2026-09-30", "WIPRO", "BSE"),
]

# Fallback current list (used only if the NSE CSV cannot be downloaded and no
# cached universe file exists).
FALLBACK_CURRENT = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BSE",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA",
    "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH",
    "HDFCBANK", "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC",
    "INFY", "INDIGO", "JSWSTEEL", "JIOFIN", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "MAXHEALTH", "NTPC", "NESTLEIND", "ONGC", "POWERGRID",
    "RELIANCE", "SBILIFE", "SHRIRAMFIN", "SBIN", "SUNPHARMA", "TCS",
    "TATACONSUM", "TMPV", "TATASTEEL", "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
]

_CACHE: dict = {}


def ticker_for(symbol: str) -> str:
    return TICKER_OVERRIDES.get(symbol, f"{symbol}.NS")


def fetch_current_constituents() -> pd.DataFrame:
    """Fetch the current official Nifty 50 constituent list from NSE."""
    r = requests.get(NIFTY50_LIST_URL, headers=HEADERS, timeout=25)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    if len(df) < 40:
        raise RuntimeError(f"Unexpected Nifty 50 list length: {len(df)}")
    return df.rename(columns={"Company Name": "company", "Industry": "industry",
                              "Symbol": "symbol"})


def _all_symbols() -> list[str]:
    syms = set(FALLBACK_CURRENT)
    for _, ex, inc in HISTORICAL_CHANGES:
        syms.add(ex)
        syms.add(inc)
    return sorted(syms)


def _fetch_yahoo_info(tickers: list[str], max_workers: int = 8) -> dict[str, dict]:
    def one(t):
        try:
            info = yf.Ticker(t).info or {}
            return t, {
                "company": info.get("longName") or info.get("shortName"),
                "sector_yahoo": info.get("sector"),
                "industry_yahoo": info.get("industry"),
                "float_shares": info.get("floatShares"),
                "shares_outstanding": info.get("sharesOutstanding"),
                "market_cap": info.get("marketCap"),
            }
        except Exception:
            return t, {}
    out = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for t, info in ex.map(one, tickers):
            out[t] = info
    return out


def build_universe_meta(refresh: bool = False) -> pd.DataFrame:
    """Build and cache metadata for every Nifty 50 constituent since 2007."""
    if UNIVERSE_PATH.exists() and not refresh:
        if "meta" not in _CACHE:
            _CACHE["meta"] = pd.read_csv(UNIVERSE_PATH)
        return _CACHE["meta"]

    try:
        cur = fetch_current_constituents()
        current_map = cur.set_index("symbol")[["company", "industry"]].to_dict("index")
    except Exception:
        current_map = {s: {"company": s, "industry": None} for s in FALLBACK_CURRENT}
    current = set(current_map)
    symbols = _all_symbols()
    available = [s for s in symbols if s not in UNAVAILABLE]
    tickers = [ticker_for(s) for s in available]
    print(f"  fetching Yahoo metadata for {len(tickers)} tickers...", flush=True)
    info = _fetch_yahoo_info(tickers)
    rows = []
    for s in symbols:
        t = ticker_for(s)
        i = info.get(t, {}) if s in available else {}
        has_info = bool(i.get("float_shares") or i.get("shares_outstanding"))
        cm = current_map.get(s, {})
        rows.append({
            "symbol": s,
            "ticker": t if (s in available and (has_info or s in current)) else None,
            "company": cm.get("company") or i.get("company") or s,
            "industry": cm.get("industry") or i.get("sector_yahoo") or "",
            "sector_yahoo": i.get("sector_yahoo"),
            "float_shares": i.get("float_shares"),
            "shares_outstanding": i.get("shares_outstanding"),
            "current_member": s in current,
            "available": bool(s in available and (has_info or s in current)),
        })
    meta = pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)
    IMPROVED_DIR.mkdir(parents=True, exist_ok=True)
    meta.to_csv(UNIVERSE_PATH, index=False)
    _CACHE["meta"] = meta
    return meta


def _download_batch(tickers: list[str], start: str = "2007-01-01") -> dict[str, pd.DataFrame]:
    raw = yf.download(tickers, start=start, end=None, auto_adjust=True,
                      progress=False, threads=True, group_by="column")
    fields: dict[str, pd.DataFrame] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        avail = set(raw.columns.get_level_values(0))
        for f in ["Open", "High", "Low", "Close", "Volume"]:
            if f in avail:
                df = raw[f].copy()
                df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
                fields[f.lower()] = df.sort_index()
        # If yfinance returned a single ticker with simple columns
    elif len(tickers) == 1:
        df = raw.copy()
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        for f in ["Open", "High", "Low", "Close", "Volume"]:
            fields[f.lower()] = df[[f]].rename(columns={f: tickers[0]})
    return fields


def download_constituents_ohlcv(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Download and cache adjusted daily OHLCV for all available constituents."""
    OHLCV_DIR.mkdir(parents=True, exist_ok=True)
    meta = build_universe_meta(refresh=False)
    tickers = [t for t in meta["ticker"].dropna().tolist()]
    paths = {f: OHLCV_DIR / f"{f}.csv" for f in ["open", "high", "low", "close", "volume", "amount"]}
    if not refresh and all(p.exists() for p in paths.values()):
        return {f: pd.read_csv(p, index_col=0, parse_dates=True)
                for f, p in paths.items()}

    print(f"  downloading daily OHLCV for {len(tickers)} constituents...", flush=True)
    t0 = time.time()
    fields = _download_batch(tickers, start="2007-01-01")
    if "close" not in fields:
        raise RuntimeError("No constituent OHLCV downloaded")
    # align all fields to the close calendar and columns
    close = fields["close"].dropna(axis=1, how="all")
    for k in ["open", "high", "low", "volume"]:
        if k in fields:
            fields[k] = fields[k].reindex(index=close.index, columns=close.columns)
        else:
            fields[k] = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    # Mask stale trailing rows after the last traded volume (delisted/suspended)
    vol = fields["volume"].fillna(0.0)
    for col in close.columns:
        nz = vol.index[vol[col] > 0]
        if len(nz) and nz.max() < close.index[-1]:
            close.loc[close.index > nz.max(), col] = np.nan
            for k in ["open", "high", "low", "volume"]:
                fields[k].loc[fields[k].index > nz.max(), col] = np.nan
    fields["close"] = close
    fields["open"] = fields["open"].ffill(limit=3)
    fields["high"] = fields["high"].ffill(limit=3)
    fields["low"] = fields["low"].ffill(limit=3)
    # ensure OHLC consistency for stocks with occasional missing fields
    hi = pd.concat([fields["high"], fields["open"], close], axis=1)
    fields["high"] = hi.T.groupby(level=0).max().T.reindex(columns=close.columns)
    fields["high"] = fields["high"].where(close.notna())
    lo = pd.concat([fields["low"], fields["open"], close], axis=1)
    fields["low"] = lo.T.groupby(level=0).min().T.reindex(columns=close.columns)
    fields["low"] = fields["low"].where(close.notna())
    fields["volume"] = fields["volume"].fillna(0.0)
    fields["amount"] = (close * fields["volume"]).where(close.notna())
    for f, df in fields.items():
        df.index.name = "timestamps"
        df.to_csv(paths[f])
    print(f"  constituents OHLCV saved ({close.shape}) in {time.time()-t0:.1f}s", flush=True)
    return fields


def load_constituents_ohlcv() -> dict[str, pd.DataFrame]:
    if "ohlcv" not in _CACHE:
        _CACHE["ohlcv"] = download_constituents_ohlcv(refresh=False)
    return _CACHE["ohlcv"]


def current_symbols() -> set[str]:
    meta = build_universe_meta()
    return set(meta.loc[meta["current_member"], "symbol"])


def membership_at(dt) -> set[str]:
    """Point-in-time Nifty 50 membership rebuilt from the replacement table."""
    t = pd.Timestamp(dt).normalize()
    active = current_symbols()
    for d, excluded, included in reversed(HISTORICAL_CHANGES):
        if pd.Timestamp(d) > t:
            active.discard(included)
            active.add(excluded)
    return active


def _shares_map(meta: pd.DataFrame) -> dict[str, float]:
    m = {}
    for r in meta.itertuples():
        sh = r.float_shares if pd.notna(r.float_shares) and r.float_shares > 0 else r.shares_outstanding
        if pd.notna(sh) and sh > 0:
            m[r.symbol] = float(sh)
    return m


def build_current_weights() -> pd.DataFrame:
    """Latest free-float market-cap weights for current Nifty 50 members."""
    meta = build_universe_meta()
    ohlcv = load_constituents_ohlcv()
    close = ohlcv["close"]
    last = close.ffill().iloc[-1]
    rows = []
    for r in meta[meta["current_member"]].itertuples():
        ticker = r.ticker
        if not ticker or ticker not in last.index or not np.isfinite(last.get(ticker, np.nan)):
            continue
        sh = r.float_shares if pd.notna(r.float_shares) and r.float_shares > 0 else r.shares_outstanding
        if not pd.notna(sh) or sh <= 0:
            continue
        rows.append({
            "symbol": r.symbol, "ticker": ticker, "company": r.company,
            "industry": r.industry, "float_shares": float(sh),
            "close": float(last[ticker]),
            "float_mcap": float(sh) * float(last[ticker]),
            "weight_date": str(pd.Timestamp(close.index[-1]).date()),
        })
    w = pd.DataFrame(rows)
    w["weight"] = w["float_mcap"] / w["float_mcap"].sum()
    w = w.sort_values("weight", ascending=False).reset_index(drop=True)
    w.to_csv(WEIGHTS_PATH, index=False)
    _CACHE["weights"] = w
    return w


def load_current_weights() -> pd.DataFrame:
    if "weights" not in _CACHE:
        if WEIGHTS_PATH.exists():
            _CACHE["weights"] = pd.read_csv(WEIGHTS_PATH)
        else:
            _CACHE["weights"] = build_current_weights()
    return _CACHE["weights"]


def weights_at(origin, symbols: set[str] | None = None) -> pd.Series:
    """Approximate free-float weights at a historical origin date.

    Uses latest float-share counts x the stock's close on ``origin`` (ffilled
    up to 10 days for holidays).  Falls back to equal weights for names
    without share counts.  Restricted to point-in-time members.
    """
    meta = build_universe_meta()
    ohlcv = load_constituents_ohlcv()
    close = ohlcv["close"]
    t = pd.Timestamp(origin).normalize()
    members = membership_at(t) if symbols is None else set(symbols) & membership_at(t)
    tick_map = dict(zip(meta["symbol"], meta["ticker"]))
    shares = _shares_map(meta)
    sub = close.loc[:t].ffill(limit=10)
    if sub.empty:
        return pd.Series(dtype=float)
    px = sub.iloc[-1]
    mcaps = {}
    for sym in members:
        tick = tick_map.get(sym)
        if not tick or tick not in px.index or not np.isfinite(px.get(tick, np.nan)):
            continue
        sh = shares.get(sym)
        if sh:
            mcaps[tick] = sh * float(px[tick])
        else:
            mcaps[tick] = float(px[tick])  # arbitrary common scale; normalized below
    if not mcaps:
        return pd.Series(dtype=float)
    s = pd.Series(mcaps, dtype=float)
    return s / s.sum()


def _active_mask(meta: pd.DataFrame, tickers: list[str],
                 index: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean DataFrame: ticker is a point-in-time Nifty 50 member at date."""
    tick_by_sym = dict(zip(meta["symbol"], meta["ticker"]))
    mask = np.zeros((len(index), len(tickers)), dtype=bool)
    pos = {t: j for j, t in enumerate(tickers)}
    # membership only changes at replacement dates; evaluate at each date
    for i, dt in enumerate(index):
        members = membership_at(dt)
        for sym in members:
            tick = tick_by_sym.get(sym)
            j = pos.get(tick)
            if j is not None:
                mask[i, j] = True
    return pd.DataFrame(mask, index=index, columns=tickers)


def build_constituent_breadth(refresh: bool = False) -> pd.DataFrame:
    """Point-in-time constituent breadth / concentration / volume features.

    * equal-weight minus free-float-cap-weight 21d/63d momentum,
    * up/down-volume ratio and share of stocks with abnormal volume,
    * cross-sectional dispersion and average pairwise correlation,
    * dynamic cap-weight concentration (HHI / top-10 weight).
    """
    meta = build_universe_meta()
    ohlcv = load_constituents_ohlcv()
    close = ohlcv["close"].ffill(limit=5)
    volume = ohlcv["volume"].reindex_like(close)
    nifty = pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv", index_col=0, parse_dates=True)
    idx = nifty.index
    tickers = [t for t in meta.loc[meta["available"], "ticker"] if t in close.columns]
    ret = close[tickers].pct_change(fill_method=None)
    mask = _active_mask(meta, tickers, idx).reindex(columns=tickers).fillna(False)

    # dynamic free-float weights from latest share counts x historical price
    mm = meta[meta["ticker"].notna()].drop_duplicates("ticker").set_index("ticker")
    shares = mm["float_shares"].reindex(tickers)
    shares = shares.fillna(mm["shares_outstanding"].reindex(tickers))
    shares = shares.fillna(shares.dropna().median())
    mcap = close[tickers].mul(shares, axis=1)
    mcap = mcap.where(mask)
    w = mcap.div(mcap.sum(axis=1), axis=0)
    w_prev = w.shift(1)

    f = pd.DataFrame(index=idx)
    eq_daily = ret.where(mask).mean(axis=1)
    cap_daily = (w_prev * ret.where(mask)).sum(axis=1, min_count=5)
    f["cbreadth_eq_ret21"] = np.expm1(np.log1p(eq_daily).rolling(21, min_periods=10).sum()).reindex(idx)
    f["cbreadth_cap_ret21"] = np.expm1(np.log1p(cap_daily).rolling(21, min_periods=10).sum()).reindex(idx)
    eq63 = np.expm1(np.log1p(eq_daily).rolling(63, min_periods=30).sum())
    cap63 = np.expm1(np.log1p(cap_daily).rolling(63, min_periods=30).sum())
    f["cbreadth_eq_vs_cap_21"] = f["cbreadth_eq_ret21"] - f["cbreadth_cap_ret21"]
    f["cbreadth_eq_vs_cap_63"] = eq63.reindex(idx) - cap63.reindex(idx)
    f["cbreadth_eq_ret21"] = f["cbreadth_eq_ret21"]
    f["cbreadth_cap_ret21"] = f["cbreadth_cap_ret21"]

    vol = volume[tickers].where(mask)
    up = (ret > 0) & (vol > 0)
    dn = (ret < 0) & (vol > 0)
    up_vol = (vol * up).rolling(21, min_periods=10).sum().sum(axis=1, min_count=5)
    dn_vol = (vol * dn).rolling(21, min_periods=10).sum().sum(axis=1, min_count=5)
    f["cbreadth_up_vol_ratio21"] = np.log((up_vol + 1.0) / (dn_vol + 1.0)).reindex(idx)
    vol_med = vol.rolling(21, min_periods=10).median()
    f["cbreadth_vol_breakout"] = (vol > 1.5 * vol_med).where(mask & vol.notna()).mean(axis=1).reindex(idx)
    f["cbreadth_cs_disp21"] = ret.where(mask).std(axis=1).rolling(21, min_periods=10).mean().reindex(idx)

    # average pairwise correlation, sampled every 5 trading days
    corr_vals = pd.Series(np.nan, index=idx)
    raw_ret = close[tickers].pct_change(fill_method=None)
    for i in range(63, len(idx), 5):
        win = raw_ret.iloc[i - 62:i + 1]
        ok = win.columns[win.notna().sum() >= 30]
        if len(ok) < 5:
            continue
        c = win[ok].corr().to_numpy(float)
        iu = np.triu_indices_from(c, k=1)
        v = c[iu]
        v = v[np.isfinite(v)]
        if len(v):
            corr_vals.iloc[i] = float(np.mean(v))
    f["cbreadth_avg_corr63"] = corr_vals.ffill(limit=5).reindex(idx)
    f["cbreadth_cap_concentration"] = (w ** 2).sum(axis=1, min_count=10).reindex(idx)
    top10 = w.apply(lambda row: row.nlargest(10).sum() if row.notna().sum() >= 10 else np.nan, axis=1)
    f["cbreadth_top10_weight"] = top10.reindex(idx)
    f["cbreadth_count"] = mask.sum(axis=1).astype(float).reindex(idx)
    f = f.replace([np.inf, -np.inf], np.nan).reindex(columns=CONSTITUENT_FEATURES)
    f.index.name = "timestamps"
    STOCK_BREADTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(STOCK_BREADTH_PATH)
    return f


def load_constituent_breadth() -> pd.DataFrame:
    if STOCK_BREADTH_PATH.exists():
        return pd.read_csv(STOCK_BREADTH_PATH, index_col=0, parse_dates=True)
    return build_constituent_breadth()
