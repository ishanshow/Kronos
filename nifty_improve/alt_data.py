"""Phase-3 orthogonal data: global rates/risk, ETFs, stock F&O, option tails, news.

All datasets are public, end-of-day and cached locally.  Every feature is
strictly causal: US-listed instruments are lagged one Indian trading day
(their close happens after the Indian close), Asian markets and Nifty 500 are
same-day, and news/flow series are lagged one day as in the existing pipeline.
"""
from __future__ import annotations

import io
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from . import IMPROVED_DIR
from .constituents import (
    CONSTITUENT_FEATURES,
    STOCK_BREADTH_PATH,
    build_constituent_breadth,
    build_universe_meta,
    load_constituent_breadth,
    load_constituents_ohlcv,
)
from .derivatives import (
    _bhavcopy_urls,
    _option_mid_price,
    _retry_get,
    implied_vol,
)

ALT_MACRO_PATH = IMPROVED_DIR / "alt_macro_closes.csv"
ALT_MACRO_FEATURES_PATH = IMPROVED_DIR / "alt_macro_features.csv"
ETF_PATH = IMPROVED_DIR / "etf_features.csv"
STOCK_DERIV_PATH = IMPROVED_DIR / "stock_deriv_features.csv"
STOCK_DERIV_LATEST_PATH = IMPROVED_DIR / "stock_deriv_latest.csv"
OPTION2_PATH = IMPROVED_DIR / "option_enhanced_features.csv"
NEWS2_PATH = IMPROVED_DIR / "news_uncertainty_features.csv"
ALT_FEATURES_PATH = IMPROVED_DIR / "alt_features.csv"

ALT_MACRO_TICKERS = {
    "usvix": "^VIX", "vvix": "^VVIX", "us5y": "^FVX", "us30y": "^TYX",
    "us3m": "^IRX", "inda": "INDA", "eem": "EEM", "copper": "HG=F",
    "brent": "BZ=F", "nikkei": "^N225", "hsi": "^HSI",
    "shanghai": "000001.SS", "kospi": "^KS11", "nifty500": "^CRSLDX",
}
US_TICKERS = ["usvix", "vvix", "us5y", "us30y", "us3m", "inda", "eem", "copper", "brent"]
ASIA_TICKERS = ["nikkei", "hsi", "shanghai", "kospi"]

ALT_MACRO_FEATURES = [
    "alt_usvix", "alt_usvix_chg5", "alt_vix_ratio", "alt_vvix_z",
    "alt_us5y_chg21", "alt_us30y_chg21", "alt_us3m_chg21",
    "alt_yc_5_30", "alt_yc_5_30_chg21", "alt_yc_10_3m",
    "alt_inda_ret5", "alt_inda_ret21", "alt_eem_ret21", "alt_em_spread21",
    "alt_asia_ret5", "alt_asia_ret21", "alt_copper_gold_chg21",
    "alt_brent_ret21", "alt_nifty500_rs21", "alt_nifty500_rs63",
]

ETF_TICKERS = {"niftybees": "NIFTYBEES.NS", "bankbees": "BANKBEES.NS",
               "itbees": "ITBEES.NS"}
ETF_FEATURES = [
    "etf_nbees_ret5", "etf_nbees_ret21", "etf_nbees_turnover_z21",
    "etf_nbees_vol5_21", "etf_nbees_flow21", "etf_bank_rs21",
    "etf_it_rs21", "etf_bank_flow21", "etf_it_flow21",
]

STOCK_DERIV_FEATURES = [
    "sfut_avail", "sfut_n", "sfut_oi_chg_med", "sfut_oi_chg_breadth",
    "sfut_basis_med_ann", "sfut_basis_breadth", "sfut_long_buildup",
    "sfut_short_buildup", "sfut_oi_conc", "sopt_avail", "sopt_pcr_oi",
    "sopt_pcr_vol", "sopt_put_call_oi_chg_ratio",
]

OPTION2_FEATURES = [
    "opt2_avail", "opt2_skew_5pct", "opt2_put_wing_10pct",
    "opt2_call_wing_10pct", "opt2_iv_minus_rv", "opt2_straddle_ratio",
    "opt2_gex_proxy", "opt2_otm_put_share", "opt2_otm_call_share",
    "opt2_far_iv", "opt2_pcr_far",
]

NEWS2_FEATURES = [
    "news2_polarity", "news2_volume_z", "news2_event_intensity",
    "news2_sent_vol21", "news2_neg_ratio_z",
]

ALT_FEATURES = (ALT_MACRO_FEATURES + ETF_FEATURES + STOCK_DERIV_FEATURES +
                OPTION2_FEATURES + NEWS2_FEATURES + CONSTITUENT_FEATURES)


def _nifty_index() -> pd.DatetimeIndex:
    nifty = pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv",
                        index_col=0, parse_dates=True)
    return pd.DatetimeIndex(nifty.index)


def _yf_close_download(tickers: dict[str, str], start: str = "2007-01-01") -> pd.DataFrame:
    names = list(tickers.keys())
    ys = list(tickers.values())
    raw = yf.download(ys, start=start, end=None, auto_adjust=True,
                      progress=False, threads=True, group_by="column")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy() if "Close" in raw.columns.get_level_values(0) else pd.DataFrame()
        close = close.rename(columns={v: k for k, v in tickers.items()})
    else:
        close = pd.DataFrame({names[0]: raw["Close"]}) if "Close" in raw.columns else pd.DataFrame()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    return close.sort_index()


# ---------------------------------------------------------------------------
# Global cross-asset / rates / risk
# ---------------------------------------------------------------------------
def download_alt_macro(refresh: bool = False) -> pd.DataFrame:
    if ALT_MACRO_PATH.exists() and not refresh:
        return pd.read_csv(ALT_MACRO_PATH, index_col=0, parse_dates=True)
    close = _yf_close_download(ALT_MACRO_TICKERS)
    close.index.name = "timestamps"
    close.to_csv(ALT_MACRO_PATH)
    return close


def build_alt_macro_features(refresh: bool = False) -> pd.DataFrame:
    if ALT_MACRO_FEATURES_PATH.exists() and not refresh:
        return pd.read_csv(ALT_MACRO_FEATURES_PATH, index_col=0, parse_dates=True)
    raw = download_alt_macro(refresh=refresh)
    idx = _nifty_index()
    macro = pd.read_csv(IMPROVED_DIR / "macro_closes.csv", index_col=0, parse_dates=True)
    raw = raw.reindex(idx).ffill(limit=5)
    us = raw[US_TICKERS].shift(1)  # US close is known only next Indian session
    asia = raw[ASIA_TICKERS]

    f = pd.DataFrame(index=idx)
    f["alt_usvix"] = us["usvix"]
    f["alt_usvix_chg5"] = us["usvix"].pct_change(5)
    if "vix" in macro.columns:
        f["alt_vix_ratio"] = np.log((macro["vix"].reindex(idx).ffill(limit=5) + 1e-9) /
                                    (us["usvix"] + 1e-9))
    f["alt_vvix_z"] = (us["vvix"] - us["vvix"].rolling(252, min_periods=60).mean()) / (
        us["vvix"].rolling(252, min_periods=60).std() + 1e-9)
    f["alt_us5y_chg21"] = us["us5y"].diff(21)
    f["alt_us30y_chg21"] = us["us30y"].diff(21)
    f["alt_us3m_chg21"] = us["us3m"].diff(21)
    f["alt_yc_5_30"] = us["us30y"] - us["us5y"]
    f["alt_yc_5_30_chg21"] = f["alt_yc_5_30"].diff(21)
    if "us10y" in macro.columns:
        f["alt_yc_10_3m"] = macro["us10y"].reindex(idx).ffill(limit=5).shift(1) - us["us3m"]
    f["alt_inda_ret5"] = us["inda"].pct_change(5)
    f["alt_inda_ret21"] = us["inda"].pct_change(21)
    f["alt_eem_ret21"] = us["eem"].pct_change(21)
    f["alt_em_spread21"] = f["alt_inda_ret21"] - f["alt_eem_ret21"]
    f["alt_asia_ret5"] = (np.log(asia).diff(5)).mean(axis=1)
    f["alt_asia_ret21"] = (np.log(asia).diff(21)).mean(axis=1)
    if "gold" in macro.columns:
        gold_ret21 = macro["gold"].reindex(idx).ffill(limit=5).shift(1).pct_change(21)
        f["alt_copper_gold_chg21"] = us["copper"].pct_change(21) - gold_ret21
    f["alt_brent_ret21"] = us["brent"].pct_change(21)
    nifty_ret21 = np.log(pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv", index_col=0,
                                     parse_dates=True)["close"]).diff(21)
    nifty_ret63 = np.log(pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv", index_col=0,
                                     parse_dates=True)["close"]).diff(63)
    f["alt_nifty500_rs21"] = np.log(raw["nifty500"]).diff(21) - nifty_ret21.reindex(idx)
    f["alt_nifty500_rs63"] = np.log(raw["nifty500"]).diff(63) - nifty_ret63.reindex(idx)
    f = f.replace([np.inf, -np.inf], np.nan)
    f = f.reindex(columns=ALT_MACRO_FEATURES)
    f.index.name = "timestamps"
    f.to_csv(ALT_MACRO_FEATURES_PATH)
    return f


# ---------------------------------------------------------------------------
# ETFs (turnover / flow proxies and sector ETF relative strength)
# ---------------------------------------------------------------------------
def build_etf_features(refresh: bool = False) -> pd.DataFrame:
    if ETF_PATH.exists() and not refresh:
        return pd.read_csv(ETF_PATH, index_col=0, parse_dates=True)
    names = list(ETF_TICKERS.keys())
    raw = yf.download(list(ETF_TICKERS.values()), start="2007-01-01", end=None,
                      auto_adjust=True, progress=False, threads=True, group_by="column")
    close = raw["Close"].rename(columns={v: k for k, v in ETF_TICKERS.items()})
    vol = raw["Volume"].rename(columns={v: k for k, v in ETF_TICKERS.items()})
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    vol.index = pd.DatetimeIndex(vol.index).tz_localize(None).normalize()
    idx = _nifty_index()
    close = close.reindex(idx).ffill(limit=5)
    vol = vol.reindex(idx).fillna(0.0)
    turnover = close * vol
    ret = close.pct_change(fill_method=None)

    f = pd.DataFrame(index=idx)
    nb, bk, it = "niftybees", "bankbees", "itbees"
    if nb in close.columns:
        log_to = np.log1p(turnover[nb])
        to_z = (log_to.rolling(21, min_periods=10).mean() -
                log_to.rolling(252, min_periods=60).mean()) / (
            log_to.rolling(252, min_periods=60).std() + 1e-9)
        f["etf_nbees_ret5"] = close[nb].pct_change(5)
        f["etf_nbees_ret21"] = close[nb].pct_change(21)
        f["etf_nbees_turnover_z21"] = to_z
        f["etf_nbees_vol5_21"] = (turnover[nb].rolling(5).mean() /
                                  (turnover[nb].rolling(21).mean() + 1e-9) - 1.0)
        signed = np.sign(ret[nb]).fillna(0.0) * turnover[nb]
        f["etf_nbees_flow21"] = (signed.rolling(21, min_periods=10).sum() /
                                 (turnover[nb].rolling(21, min_periods=10).sum() + 1e-9))
    for key, short in [(bk, "bank"), (it, "it")]:
        if key in close.columns and nb in close.columns:
            f[f"etf_{short}_rs21"] = close[key].pct_change(21) - close[nb].pct_change(21)
            signed = np.sign(ret[key]).fillna(0.0) * turnover[key]
            f[f"etf_{short}_flow21"] = (signed.rolling(21, min_periods=10).sum() /
                                        (turnover[key].rolling(21, min_periods=10).sum() + 1e-9))
    f = f.replace([np.inf, -np.inf], np.nan).reindex(columns=[c for c in ETF_FEATURES
                                                             if c in f.columns])
    # fill any absent columns (e.g., ITBEES listed only in 2020)
    for c in ETF_FEATURES:
        if c not in f.columns:
            f[c] = np.nan
    f = f[ETF_FEATURES]
    f.index.name = "timestamps"
    f.to_csv(ETF_PATH)
    return f


# ---------------------------------------------------------------------------
# Stock futures & options aggregates from full NSE F&O bhavcopy
# ---------------------------------------------------------------------------
def _parse_full_bhavcopy(content: bytes) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    try:
        z = zipfile.ZipFile(io.BytesIO(content))
        raw = pd.read_csv(z.open(z.namelist()[0]))
    except Exception:
        return None
    if "FinInstrmTp" in raw.columns:
        raw["TckrSymb"] = raw["TckrSymb"].astype(str).str.upper().str.strip()
        fut = raw[raw["FinInstrmTp"] == "STF"].copy()
        opt = raw[raw["FinInstrmTp"] == "STO"].copy()
        for d in (fut, opt):
            d["expiry"] = pd.to_datetime(d["XpryDt"], errors="coerce")
            d["close"] = pd.to_numeric(d["ClsPric"], errors="coerce")
            d["settle"] = pd.to_numeric(d["SttlmPric"], errors="coerce")
            d["oi"] = pd.to_numeric(d["OpnIntrst"], errors="coerce")
            d["chg_oi"] = pd.to_numeric(d["ChngInOpnIntrst"], errors="coerce")
            d["volume"] = pd.to_numeric(d["TtlTradgVol"], errors="coerce")
            d["underlying"] = pd.to_numeric(d.get("UndrlygPric"), errors="coerce")
        opt["strike"] = pd.to_numeric(opt["StrkPric"], errors="coerce")
        opt["opt_type"] = opt["OptnTp"].astype(str).str.upper()
        return fut, opt
    # old bhavcopy format (pre July 2024)
    if "INSTRUMENT" in raw.columns:
        raw["SYMBOL"] = raw["SYMBOL"].astype(str).str.upper().str.strip()
        raw["TckrSymb"] = raw["SYMBOL"]
        fut = raw[raw["INSTRUMENT"] == "FUTSTK"].copy()
        opt = raw[raw["INSTRUMENT"] == "OPTSTK"].copy()
        for d in (fut, opt):
            d["expiry"] = pd.to_datetime(d["EXPIRY_DT"], errors="coerce")
            d["close"] = pd.to_numeric(d["CLOSE"], errors="coerce")
            d["settle"] = pd.to_numeric(d["SETTLE_PR"], errors="coerce")
            d["oi"] = pd.to_numeric(d["OPEN_INT"], errors="coerce")
            d["chg_oi"] = pd.to_numeric(d["CHG_IN_OI"], errors="coerce")
            d["volume"] = pd.to_numeric(d["CONTRACTS"], errors="coerce")
            d["underlying"] = np.nan
        opt["strike"] = pd.to_numeric(opt["STRIKE_PR"], errors="coerce")
        opt["opt_type"] = opt["OPTION_TYP"].astype(str).str.upper()
        return fut, opt
    return None


def _empty_stock_deriv() -> dict:
    d = {k: np.nan for k in STOCK_DERIV_FEATURES}
    d["sfut_avail"] = 0.0
    d["sopt_avail"] = 0.0
    return d


def _fetch_stock_deriv_one(trade_date: pd.Timestamp):
    d = pd.Timestamp(trade_date).normalize()
    for url in _bhavcopy_urls(d.date()):
        r = _retry_get(url, timeout=30, retries=2)
        if r is None or len(r.content) < 1000:
            continue
        parsed = _parse_full_bhavcopy(r.content)
        if parsed is not None:
            return d, parsed, url
    return d, None, None


def _stock_deriv_from_parsed(d: pd.Timestamp, fut: pd.DataFrame, opt: pd.DataFrame,
                             close_wide: pd.DataFrame, ticker_by_sym: dict[str, str],
                             close_unadj: pd.DataFrame | None = None) -> tuple[dict, pd.DataFrame]:
    rec = _empty_stock_deriv()
    snap = pd.DataFrame()
    if fut is not None and len(fut):
        fut = fut[fut["expiry"] >= d].dropna(subset=["expiry", "close"])
        fut = fut.sort_values("expiry").groupby("TckrSymb", as_index=False).first()
        # underlying price fallback: unadjusted close (matches bhavcopy price
        # units for old-format files), then adjusted close as a last resort.
        px_on = close_wide.loc[:d].ffill(limit=5).iloc[-1] if len(close_wide.loc[:d]) else pd.Series(dtype=float)
        prev_on = close_wide.loc[:d].iloc[-2] if len(close_wide.loc[:d]) >= 2 else px_on
        unadj_on = pd.Series(dtype=float)
        if close_unadj is not None and len(close_unadj.loc[:d]):
            unadj_on = close_unadj.loc[:d].ffill(limit=5).iloc[-1]
        und = []
        ret = []
        for r in fut.itertuples():
            sym = r.TckrSymb
            tick = ticker_by_sym.get(sym)
            u = r.underlying if np.isfinite(r.underlying) and r.underlying > 0 else np.nan
            if tick and tick in px_on.index and np.isfinite(px_on.get(tick, np.nan)):
                cp = float(px_on[tick])
                pv = float(prev_on.get(tick, np.nan)) if tick in prev_on.index else np.nan
                ret.append(cp / pv - 1.0 if np.isfinite(pv) and pv > 0 else np.nan)
            else:
                ret.append(np.nan)
            if not np.isfinite(u) and tick and tick in unadj_on.index and np.isfinite(unadj_on.get(tick, np.nan)):
                u = float(unadj_on[tick])
            und.append(u if np.isfinite(u) and u > 0 else np.nan)
        fut = fut.reset_index(drop=True)
        fut["underlying"] = und
        fut["ret"] = ret
        dd = np.maximum((fut["expiry"] - d).dt.days.to_numpy(float), 1.0)
        fut["basis_ann"] = (fut["close"] / fut["underlying"] - 1.0) * 365.0 / dd
        fut.loc[fut["basis_ann"].abs() > 2.0, "basis_ann"] = np.nan
        fut["oi_chg_pct"] = np.clip(fut["chg_oi"] / np.maximum(fut["oi"] - fut["chg_oi"], 1.0), -1.0, 1.0)
        valid = fut[fut["oi"] > 0]
        rec["sfut_avail"] = 1.0 if len(valid) else 0.0
        rec["sfut_n"] = float(len(valid))
        if len(valid):
            rec["sfut_oi_chg_med"] = float(valid["oi_chg_pct"].median())
            rec["sfut_oi_chg_breadth"] = float((valid["chg_oi"] > 0).mean())
            b = valid["basis_ann"].replace([np.inf, -np.inf], np.nan).dropna()
            if len(b):
                rec["sfut_basis_med_ann"] = float(b.median())
                rec["sfut_basis_breadth"] = float((b > 0).mean())
            pn = valid.dropna(subset=["ret"])
            if len(pn):
                rec["sfut_long_buildup"] = float(((pn["ret"] > 0) & (pn["chg_oi"] > 0)).mean())
                rec["sfut_short_buildup"] = float(((pn["ret"] < 0) & (pn["chg_oi"] > 0)).mean())
            tot_oi = float(valid["oi"].sum())
            if tot_oi > 0:
                rec["sfut_oi_conc"] = float(valid["oi"].nlargest(10).sum() / tot_oi)
            cols = ["TckrSymb", "expiry", "close", "underlying", "basis_ann", "oi",
                    "chg_oi", "oi_chg_pct", "volume", "ret"]
            snap = fut[cols].copy()
            snap.insert(0, "date", d.strftime("%Y-%m-%d"))
    if opt is not None and len(opt):
        opt = opt[opt["expiry"] >= d]
        ce = opt[opt["opt_type"] == "CE"]
        pe = opt[opt["opt_type"] == "PE"]
        c_oi, p_oi = float(ce["oi"].sum()), float(pe["oi"].sum())
        c_vol, p_vol = float(ce["volume"].sum()), float(pe["volume"].sum())
        if c_oi > 0:
            rec["sopt_avail"] = 1.0
            rec["sopt_pcr_oi"] = p_oi / c_oi
            if c_vol > 0:
                rec["sopt_pcr_vol"] = p_vol / c_vol
            c_chg, p_chg = float(ce["chg_oi"].sum()), float(pe["chg_oi"].sum())
            rec["sopt_put_call_oi_chg_ratio"] = float(np.clip((p_chg - c_chg) / (c_oi + p_oi + 1.0), -1, 1))
    return rec, snap


def _load_unadjusted_closes() -> pd.DataFrame | None:
    """Unadjusted constituent closes for matching old-format bhavcopy prices."""
    p = IMPROVED_DIR / "constituents_ohlcv" / "close_unadjusted.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0, parse_dates=True)
    try:
        meta = build_universe_meta()
        tickers = [t for t in meta["ticker"].dropna().tolist()]
        raw = yf.download(tickers, start="2007-01-01", end=None, auto_adjust=False,
                          progress=False, threads=True, group_by="column")
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"].copy()
        else:
            close = pd.DataFrame({tickers[0]: raw["Close"]})
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        close.index.name = "timestamps"
        p.parent.mkdir(parents=True, exist_ok=True)
        close.to_csv(p)
        return close
    except Exception as exc:
        print(f"  warning: could not load unadjusted closes: {exc}", flush=True)
        return None


def build_stock_deriv_features(dates: list[pd.Timestamp] | None = None,
                               refresh: bool = False, max_workers: int = 6) -> pd.DataFrame:
    """Aggregate stock futures/options positioning for each origin date."""
    cached = pd.DataFrame()
    if STOCK_DERIV_PATH.exists():
        cached = pd.read_csv(STOCK_DERIV_PATH, index_col=0, parse_dates=True)
        cached.index = pd.DatetimeIndex(cached.index).normalize()
    if dates is None:
        if len(cached) and not refresh:
            return cached
        meta = pd.read_csv(IMPROVED_DIR.parent / "overlay" / "meta.csv", parse_dates=["origin_date"])
        target = sorted({pd.Timestamp(d).normalize() for d in meta["origin_date"]})
        target += [pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-30")]
        idx = _nifty_index()
        if len(idx):
            target.append(pd.Timestamp(idx[-1]).normalize())
        target = sorted(set(target))
        todo = target if refresh else [d for d in target if d not in cached.index]
    else:
        uniq = sorted({pd.Timestamp(d).normalize() for d in dates})
        todo = uniq if refresh else [d for d in uniq if d not in cached.index]
        if not todo:
            return cached
    uniq = sorted(set(todo))
    meta = build_universe_meta()
    close_wide = load_constituents_ohlcv()["close"]
    close_unadj = _load_unadjusted_closes() if todo else None
    ticker_by_sym = {r.symbol: r.ticker for r in meta.itertuples()
                     if pd.notna(r.ticker)}
    print(f"[stock-deriv] fetching {len(todo)} full bhavcopy dates...", flush=True)
    t0 = time.time()
    rows = []
    latest_snap = pd.DataFrame()
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_fetch_stock_deriv_one, todo))
        for d, parsed, url in results:
            if parsed is None:
                rec = _empty_stock_deriv()
                snap = pd.DataFrame()
            else:
                rec, snap = _stock_deriv_from_parsed(d, parsed[0], parsed[1],
                                                     close_wide, ticker_by_sym,
                                                     close_unadj=close_unadj)
                if d == max(todo) and len(snap):
                    latest_snap = snap
            rec["timestamps"] = d
            rows.append(rec)
        add = pd.DataFrame(rows).set_index("timestamps").sort_index()
        add.index = pd.DatetimeIndex(add.index).normalize()
        if len(cached):
            cached = cached.drop(index=[d for d in todo if d in cached.index], errors="ignore")
        cached = add if cached.empty else pd.concat([cached, add]).sort_index()
        cached = cached[~cached.index.duplicated(keep="last")]
        for c in STOCK_DERIV_FEATURES:
            if c not in cached.columns:
                cached[c] = np.nan
        cached[STOCK_DERIV_FEATURES].to_csv(STOCK_DERIV_PATH)
        if len(latest_snap):
            latest_snap.to_csv(STOCK_DERIV_LATEST_PATH, index=False)
        print(f"[stock-deriv] done in {time.time()-t0:.1f}s, rows={len(cached)}", flush=True)
    return cached[STOCK_DERIV_FEATURES]


# ---------------------------------------------------------------------------
# Option surface enhancements (gamma / skew / implied-vs-realised)
# ---------------------------------------------------------------------------
def _bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return float(pdf / (S * sigma * math.sqrt(T)))


def build_option_enhanced_features(refresh: bool = False) -> pd.DataFrame:
    if OPTION2_PATH.exists() and not refresh:
        return pd.read_csv(OPTION2_PATH, index_col=0, parse_dates=True)
    cache = IMPROVED_DIR / "derivatives_cache"
    files = sorted(cache.glob("nifty_*.csv")) if cache.exists() else []
    nifty = pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv", index_col=0, parse_dates=True)
    close = nifty["close"]
    rv21 = np.log(close).diff().rolling(21).std() * np.sqrt(252.0)
    rows = []
    r = 0.065
    for fp in files:
        date_str = fp.stem.replace("nifty_", "")
        try:
            d = pd.Timestamp(date_str).normalize()
        except Exception:
            continue
        if d not in close.index:
            prev = close.index[close.index <= d]
            if len(prev) == 0:
                continue
            d = prev[-1]
        spot = float(close.loc[d])
        df = pd.read_csv(fp, parse_dates=["expiry"])
        rec = {k: np.nan for k in OPTION2_FEATURES}
        rec["opt2_avail"] = 0.0
        if df.empty or "kind" not in df.columns:
            rec["timestamps"] = d
            rows.append(rec)
            continue
        opt = df[df["kind"].isin(["CE", "PE"]) & (df["expiry"] > d)].copy()
        if opt.empty:
            rec["timestamps"] = d
            rows.append(rec)
            continue
        expiries = sorted(opt["expiry"].dropna().unique())
        try:
            stats = []
            for exp in expiries[:2]:
                sub = opt[opt["expiry"] == exp]
                ce = sub[sub["kind"] == "CE"].set_index("strike")
                pe = sub[sub["kind"] == "PE"].set_index("strike")
                common = ce.index.intersection(pe.index)
                if len(common) < 3:
                    continue
                days = max((pd.Timestamp(exp) - d).days, 1)
                T = days / 365.0
                strikes = np.array(sorted(common), dtype=float)
                atm_k = float(strikes[np.argmin(np.abs(strikes - spot))])

                def get_price(chain, k):
                    if k not in chain.index:
                        return np.nan
                    row = chain.loc[k]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    return _option_mid_price(row)

                ivs = {}
                targets = {"atm": spot, "put3": spot * 0.97, "call3": spot * 1.03,
                           "put5": spot * 0.95, "call5": spot * 1.05,
                           "put10": spot * 0.90, "call10": spot * 1.10}
                for label, target in targets.items():
                    k = float(strikes[np.argmin(np.abs(strikes - target))])
                    is_call = label.startswith("call")
                    chain = ce if is_call else pe
                    ivs[label] = implied_vol(get_price(chain, k), spot, k, T, r, is_call)
                atm_ivs = [v for v in [ivs["atm"]] if np.isfinite(v)]
                # CE/PE at ATM for a better ATM IV
                ivs["atm_ce"] = implied_vol(get_price(ce, atm_k), spot, atm_k, T, r, True)
                ivs["atm_pe"] = implied_vol(get_price(pe, atm_k), spot, atm_k, T, r, False)
                atm_all = [v for v in [ivs["atm_ce"], ivs["atm_pe"]] if np.isfinite(v)]
                atm_iv = float(np.mean(atm_all)) if atm_all else np.nan
                if not np.isfinite(atm_iv):
                    atm_iv = float(np.nanmean([ivs["atm"]])) if np.isfinite(ivs["atm"]) else np.nan

                ce_oi = pd.to_numeric(ce["open_int"], errors="coerce").fillna(0.0)
                pe_oi = pd.to_numeric(pe["open_int"], errors="coerce").fillna(0.0)
                ce_oi.index = ce_oi.index.astype(float)
                pe_oi.index = pe_oi.index.astype(float)
                # OTM shares
                tot_pe = float(pe_oi.sum())
                tot_ce = float(ce_oi.sum())
                otm_put_share = float(pe_oi[pe_oi.index < 0.95 * spot].sum() / tot_pe) if tot_pe > 0 else np.nan
                otm_call_share = float(ce_oi[ce_oi.index > 1.05 * spot].sum() / tot_ce) if tot_ce > 0 else np.nan
                pcr_far = float(tot_pe / tot_ce) if tot_ce > 0 else np.nan

                # Dealer gamma exposure proxy on near-money strikes using IV
                gex = 0.0
                oi_tot = 0.0
                near = sub[sub["strike"].between(0.90 * spot, 1.10 * spot)]
                for row in near.itertuples():
                    k = float(row.strike)
                    if not np.isfinite(k) or k <= 0:
                        continue
                    oi = float(row.open_int) if np.isfinite(row.open_int) else 0.0
                    if oi <= 0:
                        continue
                    is_call = str(row.kind) == "CE"
                    price = float(row.settle) if np.isfinite(row.settle) and row.settle > 0 else float(row.close)
                    iv = implied_vol(price, spot, k, T, r, is_call)
                    if not np.isfinite(iv) or iv <= 0:
                        iv = atm_iv
                    if not np.isfinite(iv):
                        continue
                    gamma = _bs_gamma(spot, k, T, r, float(iv))
                    sign = 1.0 if is_call else -1.0
                    gex += sign * oi * gamma * spot * spot * 0.01
                    oi_tot += oi
                gex_norm = float(gex / (oi_tot * spot)) if oi_tot > 0 else np.nan
                stats.append({
                    "days": days, "atm_iv": atm_iv, "ivs": ivs,
                    "straddle_pct": float((get_price(ce, atm_k) + get_price(pe, atm_k)) / spot * 100.0)
                    if np.isfinite(get_price(ce, atm_k)) and np.isfinite(get_price(pe, atm_k)) else np.nan,
                    "gex": gex_norm, "otm_put_share": otm_put_share,
                    "otm_call_share": otm_call_share, "pcr": pcr_far,
                })
            if stats:
                near = stats[0]
                ivs = near["ivs"]
                rec["opt2_avail"] = 1.0
                if np.isfinite(ivs.get("put5", np.nan)) and np.isfinite(ivs.get("call5", np.nan)):
                    rec["opt2_skew_5pct"] = ivs["put5"] - ivs["call5"]
                if np.isfinite(near["atm_iv"]):
                    if np.isfinite(ivs.get("put10", np.nan)):
                        rec["opt2_put_wing_10pct"] = ivs["put10"] - near["atm_iv"]
                    if np.isfinite(ivs.get("call10", np.nan)):
                        rec["opt2_call_wing_10pct"] = ivs["call10"] - near["atm_iv"]
                    rv = float(rv21.loc[d]) if d in rv21.index and np.isfinite(rv21.loc[d]) else np.nan
                    if np.isfinite(rv):
                        rec["opt2_iv_minus_rv"] = near["atm_iv"] - rv
                    if np.isfinite(near["straddle_pct"]) and np.isfinite(rv):
                        rec["opt2_straddle_ratio"] = (near["straddle_pct"] / 100.0) / (
                            rv * math.sqrt(max(near["days"], 1) / 365.0) + 1e-9)
                rec["opt2_gex_proxy"] = near["gex"]
                rec["opt2_otm_put_share"] = near["otm_put_share"]
                rec["opt2_otm_call_share"] = near["otm_call_share"]
                rec["opt2_pcr_far"] = near["pcr"]
                if len(stats) >= 2:
                    rec["opt2_far_iv"] = stats[1]["atm_iv"]
        except Exception:
            pass
        rec["timestamps"] = d
        rows.append(rec)
    out = pd.DataFrame(rows)
    if out.empty:
        out = pd.DataFrame(columns=["timestamps"] + OPTION2_FEATURES).set_index("timestamps")
    else:
        out = out.set_index("timestamps").sort_index()
        out = out[~out.index.duplicated(keep="last")]
    out.index = pd.DatetimeIndex(out.index)
    for c in OPTION2_FEATURES:
        if c not in out.columns:
            out[c] = np.nan
    out[OPTION2_FEATURES].to_csv(OPTION2_PATH)
    return out[OPTION2_FEATURES]


# ---------------------------------------------------------------------------
# News uncertainty features
# ---------------------------------------------------------------------------
def build_news_uncertainty_features(refresh: bool = False) -> pd.DataFrame:
    if NEWS2_PATH.exists() and not refresh:
        return pd.read_csv(NEWS2_PATH, index_col=0, parse_dates=True)
    idx = _nifty_index()
    nd = pd.read_csv(IMPROVED_DIR / "news_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    f = pd.DataFrame(index=idx)
    nd = nd.reindex(idx.union(nd.index)).sort_index()
    pos = nd.get("news_pos_ratio", pd.Series(0.0, index=nd.index)).fillna(0.0)
    neg = nd.get("news_neg_ratio", pd.Series(0.0, index=nd.index)).fillna(0.0)
    cnt = nd.get("news_count", pd.Series(0.0, index=nd.index)).astype(float).fillna(0.0)
    sent = nd.get("news_sent", pd.Series(0.0, index=nd.index)).astype(float).fillna(0.0)
    ev_cols = [c for c in nd.columns if c.startswith("ev_")]
    feats_daily = pd.DataFrame({
        "news2_polarity": pos - neg,
        "news2_volume_z": (cnt - cnt.rolling(21, min_periods=10).mean()) /
                          (cnt.rolling(21, min_periods=10).std() + 1e-9),
        "news2_event_intensity": nd[ev_cols].fillna(0.0).sum(axis=1) if ev_cols else 0.0,
        "news2_sent_vol21": sent.rolling(21, min_periods=10).std(),
        "news2_neg_ratio_z": (neg - neg.rolling(21, min_periods=10).mean()) /
                             (neg.rolling(21, min_periods=10).std() + 1e-9),
    }, index=nd.index)
    # news is published during/after the day -> lag one Indian trading day
    feats_daily = feats_daily.reindex(idx.union(feats_daily.index)).sort_index().ffill(limit=3)
    feats_daily = feats_daily.shift(1).reindex(idx)
    f = feats_daily[NEWS2_FEATURES]
    f = f.replace([np.inf, -np.inf], np.nan)
    f.index.name = "timestamps"
    f.to_csv(NEWS2_PATH)
    return f


# ---------------------------------------------------------------------------
# Merge everything on the Nifty trading calendar
# ---------------------------------------------------------------------------
def build_all_alt_features(dates: list[pd.Timestamp] | None = None,
                           refresh: bool = False) -> pd.DataFrame:
    idx = _nifty_index()
    blocks = []
    try:
        am = build_alt_macro_features(refresh=refresh).reindex(idx).ffill(limit=5)
        blocks.append(am)
    except Exception as exc:
        print(f"  warning: alt macro failed: {exc}", flush=True)
        blocks.append(pd.DataFrame(0.0, index=idx, columns=ALT_MACRO_FEATURES))
    try:
        etf = build_etf_features(refresh=refresh).reindex(idx).ffill(limit=5)
        blocks.append(etf)
    except Exception as exc:
        print(f"  warning: ETF features failed: {exc}", flush=True)
        blocks.append(pd.DataFrame(0.0, index=idx, columns=ETF_FEATURES))
    try:
        sd = build_stock_deriv_features(dates=dates, refresh=refresh)
        sd = sd.reindex(idx.union(sd.index)).sort_index().ffill(limit=5).reindex(idx)
        blocks.append(sd)
    except Exception as exc:
        print(f"  warning: stock derivatives failed: {exc}", flush=True)
        blocks.append(pd.DataFrame(0.0, index=idx, columns=STOCK_DERIV_FEATURES))
    try:
        op2 = build_option_enhanced_features(refresh=refresh)
        op2 = op2.reindex(idx.union(op2.index)).sort_index().ffill(limit=5).reindex(idx)
        blocks.append(op2)
    except Exception as exc:
        print(f"  warning: option enhancements failed: {exc}", flush=True)
        blocks.append(pd.DataFrame(0.0, index=idx, columns=OPTION2_FEATURES))
    try:
        n2 = build_news_uncertainty_features(refresh=refresh).reindex(idx)
        blocks.append(n2)
    except Exception as exc:
        print(f"  warning: news uncertainty failed: {exc}", flush=True)
        blocks.append(pd.DataFrame(0.0, index=idx, columns=NEWS2_FEATURES))
    try:
        if refresh or not STOCK_BREADTH_PATH.exists():
            cb = build_constituent_breadth(refresh=refresh)
        else:
            cb = load_constituent_breadth()
        cb = cb.reindex(idx).ffill(limit=5)
        blocks.append(cb)
    except Exception as exc:
        print(f"  warning: constituent breadth failed: {exc}", flush=True)
        blocks.append(pd.DataFrame(0.0, index=idx, columns=CONSTITUENT_FEATURES))
    out = pd.concat(blocks, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    for c in ALT_FEATURES:
        if c not in out.columns:
            out[c] = np.nan
    out = out[ALT_FEATURES].replace([np.inf, -np.inf], np.nan)
    out.index.name = "timestamps"
    out.to_csv(ALT_FEATURES_PATH)
    return out


def load_alt_features() -> pd.DataFrame:
    if ALT_FEATURES_PATH.exists():
        return pd.read_csv(ALT_FEATURES_PATH, index_col=0, parse_dates=True)
    return build_all_alt_features()
