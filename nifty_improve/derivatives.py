"""Derivatives, F&O positioning and flow features for Nifty 50.

Data sources (all public, end-of-day, cached):
* NSE F&O bhavcopy archives (old + UDiFF formats) for Nifty index futures and
  options: futures basis/OI, option chain PCR, ATM IV, IV skew, term structure,
  max pain, OI walls and OI changes.
* NSE participant-wise open interest files: FII/DII/Pro/Client index futures
  and options long/short positioning, plus 5d/21d changes.
* NSDL daily FPI (foreign institutional) equity flows via the free TIGZIG CSV.
* NSE provisional FII/DII cash-market figures (2026 history via ChartMine).

Everything is end-of-day and intended to be used at the next close / forecast
origin without lookahead.
"""

from __future__ import annotations

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import IMPROVED_DIR

DERIV_CACHE = IMPROVED_DIR / "derivatives_cache"
POI_CACHE = IMPROVED_DIR / "participant_oi_cache"
DERIV_FEATURES_PATH = IMPROVED_DIR / "derivatives_features.csv"
POI_FEATURES_PATH = IMPROVED_DIR / "participant_oi_features.csv"
FLOW_FEATURES_PATH = IMPROVED_DIR / "flow_features.csv"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120 Safari/537.36"),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

OPTION_FEATURES = [
    "opt_available", "opt_near_days", "opt_expiry_count",
    "opt_pcr_oi_near", "opt_pcr_vol_near", "opt_pcr_oi_all",
    "opt_atm_iv", "opt_atm_iv_ce", "opt_atm_iv_pe", "opt_iv_skew",
    "opt_iv_term", "opt_atm_straddle_pct", "opt_max_pain_gap",
    "opt_call_wall_dist", "opt_put_wall_dist",
    "opt_call_oi_chg_pct", "opt_put_oi_chg_pct",
    "fut_basis_ann", "fut_oi_log", "fut_oi_chg_pct", "fut_vol_log",
]

PARTICIPANT_FEATURES = [
    "poi_available", "poi_fii_fut_net_ratio", "poi_fii_fut_ls_ratio",
    "poi_fii_opt_bullish_ratio", "poi_fii_total_net_ratio",
    "poi_dii_fut_net_ratio", "poi_pro_fut_net_ratio",
    "poi_client_fut_net_ratio", "poi_total_fut_net_ratio",
    "poi_fii_fut_net_chg5", "poi_fii_fut_net_chg21",
    "poi_fii_opt_bullish_chg5", "poi_fii_opt_bullish_chg21",
    "poi_fii_total_net_chg5", "poi_fii_total_net_chg21",
    "poi_dii_fut_net_chg5", "poi_dii_fut_net_chg21",
]

FLOW_FEATURES = [
    "flow_fpi_net_1d", "flow_fpi_net_5d", "flow_fpi_net_21d",
    "flow_fpi_net_21d_z", "flow_fpi_net_5d_z",
    "flow_fii_cash_net_1d", "flow_dii_cash_net_1d",
    "flow_fii_cash_net_5d", "flow_dii_cash_net_5d",
    "flow_fii_cash_net_21d", "flow_dii_cash_net_21d",
]

ALL_DERIV_FEATURES = OPTION_FEATURES + PARTICIPANT_FEATURES + FLOW_FEATURES


def _retry_get(url: str, timeout: int = 25, retries: int = 3) -> requests.Response | None:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 0:
                return r
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(0.6 * (attempt + 1))
    return None


# --------------------------------------------------------------------------
# NSE F&O bhavcopy
# --------------------------------------------------------------------------
def _bhavcopy_urls(d: date) -> list[str]:
    old = (f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d.year}/"
           f"{d.strftime('%b').upper()}/fo{d.strftime('%d%b%Y').upper()}bhav.csv.zip")
    udiff = (f"https://nsearchives.nseindia.com/content/fo/"
             f"BhavCopy_NSE_FO_0_0_0_{d.strftime('%Y%m%d')}_F_0000.csv.zip")
    return [udiff, old] if d >= date(2024, 7, 1) else [old, udiff]


def _standardize_bhavcopy(df: pd.DataFrame, new_format: bool) -> pd.DataFrame:
    if new_format:
        df = df[df["TckrSymb"].astype(str).str.upper() == "NIFTY"].copy()
        df = df[df["FinInstrmTp"].isin(["IDF", "IDO"])].copy()
        out = pd.DataFrame({
            "expiry": pd.to_datetime(df["XpryDt"], errors="coerce"),
            "kind": np.where(df["FinInstrmTp"] == "IDF", "FUT", df["OptnTp"].astype(str)),
            "strike": pd.to_numeric(df["StrkPric"], errors="coerce").fillna(0.0),
            "close": pd.to_numeric(df["ClsPric"], errors="coerce"),
            "settle": pd.to_numeric(df["SttlmPric"], errors="coerce"),
            "open": pd.to_numeric(df["OpnPric"], errors="coerce"),
            "high": pd.to_numeric(df["HghPric"], errors="coerce"),
            "low": pd.to_numeric(df["LwPric"], errors="coerce"),
            "open_int": pd.to_numeric(df["OpnIntrst"], errors="coerce"),
            "chg_oi": pd.to_numeric(df["ChngInOpnIntrst"], errors="coerce"),
            "volume": pd.to_numeric(df["TtlTradgVol"], errors="coerce"),
            "contracts": pd.to_numeric(df["TtlNbOfTxsExctd"], errors="coerce"),
            "underlying": pd.to_numeric(df["UndrlygPric"], errors="coerce"),
        })
    else:
        df = df[df["SYMBOL"].astype(str).str.upper() == "NIFTY"].copy()
        df = df[df["INSTRUMENT"].isin(["FUTIDX", "OPTIDX"])].copy()
        expiry = pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y", errors="coerce")
        out = pd.DataFrame({
            "expiry": expiry,
            "kind": np.where(df["INSTRUMENT"] == "FUTIDX", "FUT", df["OPTION_TYP"].astype(str)),
            "strike": pd.to_numeric(df["STRIKE_PR"], errors="coerce").fillna(0.0),
            "close": pd.to_numeric(df["CLOSE"], errors="coerce"),
            "settle": pd.to_numeric(df["SETTLE_PR"], errors="coerce"),
            "open": pd.to_numeric(df["OPEN"], errors="coerce"),
            "high": pd.to_numeric(df["HIGH"], errors="coerce"),
            "low": pd.to_numeric(df["LOW"], errors="coerce"),
            "open_int": pd.to_numeric(df["OPEN_INT"], errors="coerce"),
            "chg_oi": pd.to_numeric(df["CHG_IN_OI"], errors="coerce"),
            "volume": pd.to_numeric(df["CONTRACTS"], errors="coerce"),
            "contracts": pd.to_numeric(df["CONTRACTS"], errors="coerce"),
            "underlying": np.nan,
        })
    out = out.dropna(subset=["expiry", "close"])
    return out.reset_index(drop=True)


def fetch_bhavcopy_nifty(trade_date: pd.Timestamp, refresh: bool = False) -> pd.DataFrame:
    """Download and cache Nifty index futures/options rows from NSE bhavcopy."""
    DERIV_CACHE.mkdir(parents=True, exist_ok=True)
    d = pd.Timestamp(trade_date).date()
    cache = DERIV_CACHE / f"nifty_{d.isoformat()}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, parse_dates=["expiry"])
    for url in _bhavcopy_urls(d):
        r = _retry_get(url)
        if r is None:
            continue
        try:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            name = z.namelist()[0]
            raw = pd.read_csv(z.open(name))
            new_fmt = "TckrSymb" in raw.columns
            out = _standardize_bhavcopy(raw, new_fmt)
            out.to_csv(cache, index=False)
            return out
        except Exception:
            continue
    # cache an empty frame so repeats don't re-hit the network
    empty = pd.DataFrame(columns=["expiry", "kind", "strike", "close", "settle", "open",
                                  "high", "low", "open_int", "chg_oi", "volume",
                                  "contracts", "underlying"])
    empty.to_csv(cache, index=False)
    return empty


# --------------------------------------------------------------------------
# Black-Scholes IV (simple bisection; used only for ATM/OTM strikes)
# --------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + float(np.math.erf(x / np.sqrt(2.0)))) if hasattr(np, "math") else \
        0.5 * (1.0 + float(__import__("math").erf(x / np.sqrt(2.0))))


def bs_price(S: float, K: float, T: float, r: float, sigma: float, is_call: bool) -> float:
    import math
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if is_call else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    nd1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    nd2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
    if is_call:
        return S * nd1 - K * math.exp(-r * T) * nd2
    return K * math.exp(-r * T) * (1.0 - nd2) - S * (1.0 - nd1)


def implied_vol(price: float, S: float, K: float, T: float, r: float,
                is_call: bool) -> float:
    if not np.isfinite(price) or price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return np.nan
    intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
    if price < intrinsic - 1e-6:
        return np.nan
    lo, hi = 0.01, 3.0
    if bs_price(S, K, T, r, lo, is_call) > price:
        return np.nan
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, r, mid, is_call) > price:
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


def _option_mid_price(row: pd.Series) -> float:
    settle = row.get("settle", np.nan)
    close = row.get("close", np.nan)
    if np.isfinite(settle) and settle > 0:
        return float(settle)
    if np.isfinite(close) and close > 0:
        return float(close)
    return np.nan


def compute_option_features(trade_date: pd.Timestamp, spot_close: float,
                            refresh: bool = False) -> dict:
    """Compute option-chain and index-futures features for one trading date."""
    d = pd.Timestamp(trade_date).normalize()
    df = fetch_bhavcopy_nifty(d, refresh=refresh)
    feats = {k: np.nan for k in OPTION_FEATURES}
    feats["opt_available"] = 0.0
    if df is None or df.empty or not np.isfinite(spot_close) or spot_close <= 0:
        return feats

    # Index futures: nearest expiry
    fut = df[df["kind"] == "FUT"].sort_values("expiry")
    fut = fut[fut["expiry"] >= d]
    if len(fut):
        f0 = fut.iloc[0]
        f_price = float(f0["settle"] if np.isfinite(f0["settle"]) and f0["settle"] > 0
                        else f0["close"])
        days = max((f0["expiry"] - d).days, 1)
        if np.isfinite(f_price) and f_price > 0:
            basis = f_price / spot_close - 1.0
            feats["fut_basis_ann"] = basis * 365.0 / days
        feats["fut_oi_log"] = float(np.log1p(max(float(f0.get("open_int", 0.0)), 0.0)))
        f_oi = float(f0.get("open_int", 0.0))
        f_chg = float(f0.get("chg_oi", 0.0))
        prev_oi = max(f_oi - f_chg, 1.0)
        feats["fut_oi_chg_pct"] = float(np.clip(f_chg / prev_oi, -1.0, 1.0))
        feats["fut_vol_log"] = float(np.log1p(max(float(f0.get("volume", 0.0)), 0.0)))

    opt = df[df["kind"].isin(["CE", "PE"])].copy()
    opt = opt[opt["expiry"] > d]
    if opt.empty:
        return feats

    expiries = sorted(opt["expiry"].dropna().unique())
    feats["opt_available"] = 1.0
    feats["opt_expiry_count"] = float(len(expiries))
    r = 0.065

    expiry_stats = {}
    for exp in expiries[:2]:
        sub = opt[opt["expiry"] == exp].copy()
        ce = sub[sub["kind"] == "CE"].set_index("strike")
        pe = sub[sub["kind"] == "PE"].set_index("strike")
        common = ce.index.intersection(pe.index)
        if len(common) < 3:
            continue
        days = max((pd.Timestamp(exp) - d).days, 1)
        T = days / 365.0
        strikes = np.array(sorted(common), dtype=float)
        atm_k = float(strikes[np.argmin(np.abs(strikes - spot_close))])

        def get_price(chain: pd.DataFrame, k: float) -> float:
            if k not in chain.index:
                return np.nan
            row = chain.loc[k]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            return _option_mid_price(row)

        def get_iv(chain: pd.DataFrame, k: float, is_call: bool) -> float:
            return implied_vol(get_price(chain, k), spot_close, k, T, r, is_call)

        iv_ce_atm = get_iv(ce, atm_k, True)
        iv_pe_atm = get_iv(pe, atm_k, False)
        atm_ivs = [v for v in [iv_ce_atm, iv_pe_atm] if np.isfinite(v)]
        atm_iv = float(np.mean(atm_ivs)) if atm_ivs else np.nan

        # ~3% OTM put / call IV skew
        put_target = spot_close * 0.97
        call_target = spot_close * 1.03
        otm_put_k = float(strikes[np.argmin(np.abs(strikes - put_target))])
        otm_call_k = float(strikes[np.argmin(np.abs(strikes - call_target))])
        iv_put = get_iv(pe, otm_put_k, False)
        iv_call = get_iv(ce, otm_call_k, True)
        skew = (iv_put - iv_call) if (np.isfinite(iv_put) and np.isfinite(iv_call)) else np.nan

        ce_oi = ce["open_int"].fillna(0.0)
        pe_oi = pe["open_int"].fillna(0.0)
        ce_vol = ce["volume"].fillna(0.0)
        pe_vol = pe["volume"].fillna(0.0)
        ce_chg = ce["chg_oi"].fillna(0.0)
        pe_chg = pe["chg_oi"].fillna(0.0)

        pcr_oi = float(pe_oi.sum() / ce_oi.sum()) if ce_oi.sum() > 0 else np.nan
        pcr_vol = float(pe_vol.sum() / ce_vol.sum()) if ce_vol.sum() > 0 else np.nan
        straddle_pct = np.nan
        p_ce, p_pe = get_price(ce, atm_k), get_price(pe, atm_k)
        if np.isfinite(p_ce) and np.isfinite(p_pe):
            straddle_pct = float((p_ce + p_pe) / spot_close * 100.0)

        # Max pain over available strikes (nearest expiry)
        payoff = np.zeros(len(strikes))
        for j, k in enumerate(strikes):
            call_int = np.maximum(k - strikes, 0.0)
            put_int = np.maximum(strikes - k, 0.0)
            payoff[j] = float((ce_oi.reindex(strikes).fillna(0).to_numpy() * call_int).sum()
                              + (pe_oi.reindex(strikes).fillna(0).to_numpy() * put_int).sum())
        max_pain_k = float(strikes[int(np.argmin(payoff))]) if len(strikes) else np.nan

        call_wall_k = float(ce_oi.idxmax()) if len(ce_oi) and ce_oi.max() > 0 else np.nan
        put_wall_k = float(pe_oi.idxmax()) if len(pe_oi) and pe_oi.max() > 0 else np.nan

        expiry_stats[exp] = {
            "days": days, "atm_iv": atm_iv, "atm_iv_ce": iv_ce_atm, "atm_iv_pe": iv_pe_atm,
            "skew": skew, "pcr_oi": pcr_oi, "pcr_vol": pcr_vol,
            "straddle_pct": straddle_pct,
            "max_pain_gap": (max_pain_k / spot_close - 1.0) if np.isfinite(max_pain_k) else np.nan,
            "call_wall_dist": (call_wall_k / spot_close - 1.0) if np.isfinite(call_wall_k) else np.nan,
            "put_wall_dist": (put_wall_k / spot_close - 1.0) if np.isfinite(put_wall_k) else np.nan,
            "call_oi": float(ce_oi.sum()), "put_oi": float(pe_oi.sum()),
            "call_oi_chg": float(ce_chg.sum()), "put_oi_chg": float(pe_chg.sum()),
            "ce_oi": ce_oi, "pe_oi": pe_oi, "ce_vol": ce_vol, "pe_vol": pe_vol,
            "ce_chg": ce_chg, "pe_chg": pe_chg,
        }

    if expiry_stats:
        near_exp = sorted(expiry_stats.keys())[0]
        near = expiry_stats[near_exp]
        feats["opt_near_days"] = float(near["days"])
        feats["opt_pcr_oi_near"] = near["pcr_oi"]
        feats["opt_pcr_vol_near"] = near["pcr_vol"]
        feats["opt_atm_iv"] = near["atm_iv"]
        feats["opt_atm_iv_ce"] = near["atm_iv_ce"]
        feats["opt_atm_iv_pe"] = near["atm_iv_pe"]
        feats["opt_iv_skew"] = near["skew"]
        feats["opt_atm_straddle_pct"] = near["straddle_pct"]
        feats["opt_max_pain_gap"] = near["max_pain_gap"]
        feats["opt_call_wall_dist"] = near["call_wall_dist"]
        feats["opt_put_wall_dist"] = near["put_wall_dist"]

        call_chg = near["call_oi_chg"]
        put_chg = near["put_oi_chg"]
        call_prev = max(near["call_oi"] - call_chg, 1.0)
        put_prev = max(near["put_oi"] - put_chg, 1.0)
        feats["opt_call_oi_chg_pct"] = float(np.clip(call_chg / call_prev, -1.0, 1.0))
        feats["opt_put_oi_chg_pct"] = float(np.clip(put_chg / put_prev, -1.0, 1.0))

        if len(expiry_stats) >= 2:
            nxt = expiry_stats[sorted(expiry_stats.keys())[1]]
            if np.isfinite(near["atm_iv"]) and np.isfinite(nxt["atm_iv"]):
                feats["opt_iv_term"] = float(nxt["atm_iv"] - near["atm_iv"])

        all_call_oi = sum(v["call_oi"] for v in expiry_stats.values())
        all_put_oi = sum(v["put_oi"] for v in expiry_stats.values())
        if all_call_oi > 0:
            feats["opt_pcr_oi_all"] = float(all_put_oi / all_call_oi)

    return feats


# --------------------------------------------------------------------------
# Participant-wise open interest
# --------------------------------------------------------------------------
def fetch_participant_oi(trade_date: pd.Timestamp, refresh: bool = False) -> pd.DataFrame:
    POI_CACHE.mkdir(parents=True, exist_ok=True)
    d = pd.Timestamp(trade_date).date()
    cache = POI_CACHE / f"poi_{d.isoformat()}.csv"
    if cache.exists() and not refresh:
        try:
            return pd.read_csv(cache)
        except Exception:
            pass
    url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d.strftime('%d%m%Y')}.csv"
    r = _retry_get(url)
    if r is None:
        return pd.DataFrame()
    try:
        lines = r.text.strip().splitlines()
        start = next(i for i, l in enumerate(lines) if "Client Type" in l)
        df = pd.read_csv(io.StringIO("\n".join(lines[start:])), skipinitialspace=True)
        df.columns = [str(c).strip() for c in df.columns]
        df.to_csv(cache, index=False)
        return df
    except Exception:
        return pd.DataFrame()


def _participant_levels(trade_date: pd.Timestamp, refresh: bool = False) -> dict:
    """Extract FII/DII/Pro/Client index futures and options positioning."""
    out = {k: np.nan for k in PARTICIPANT_FEATURES}
    out["poi_available"] = 0.0
    df = fetch_participant_oi(trade_date, refresh=refresh)
    if df.empty or "Client Type" not in df.columns:
        return out
    df["Client Type"] = df["Client Type"].astype(str).str.strip()
    fii = df[df["Client Type"].str.upper() == "FII"]
    dii = df[df["Client Type"].str.upper() == "DII"]
    pro = df[df["Client Type"].str.upper() == "PRO"]
    cli = df[df["Client Type"].str.upper() == "CLIENT"]
    if fii.empty:
        return out

    def val(row_df, col):
        if row_df.empty:
            return np.nan
        if col not in row_df.columns:
            return np.nan
        return float(pd.to_numeric(row_df.iloc[0][col], errors="coerce"))

    def fut_net_ratio(row_df):
        lng = val(row_df, "Future Index Long")
        sht = val(row_df, "Future Index Short")
        if not (np.isfinite(lng) and np.isfinite(sht)) or (lng + sht) == 0:
            return np.nan
        return float((lng - sht) / (lng + sht))

    def fut_ls_ratio(row_df):
        lng = val(row_df, "Future Index Long")
        sht = val(row_df, "Future Index Short")
        if not (np.isfinite(lng) and np.isfinite(sht)) or (lng + sht) == 0:
            return np.nan
        return float(lng / (lng + sht))

    def opt_bullish_ratio(row_df):
        cl = val(row_df, "Option Index Call Long")
        ps = val(row_df, "Option Index Put Short")
        pl = val(row_df, "Option Index Put Long")
        cs = val(row_df, "Option Index Call Short")
        vals = [cl, ps, pl, cs]
        if any(not np.isfinite(v) for v in vals):
            return np.nan
        denom = cl + ps + pl + cs
        if denom == 0:
            return np.nan
        return float(((cl + ps) - (pl + cs)) / denom)

    def total_net_ratio(row_df):
        lng = val(row_df, "Total Long Contracts")
        sht = val(row_df, "Total Short Contracts")
        if not (np.isfinite(lng) and np.isfinite(sht)) or (lng + sht) == 0:
            return np.nan
        return float((lng - sht) / (lng + sht))

    out["poi_available"] = 1.0
    out["poi_fii_fut_net_ratio"] = fut_net_ratio(fii)
    out["poi_fii_fut_ls_ratio"] = fut_ls_ratio(fii)
    out["poi_fii_opt_bullish_ratio"] = opt_bullish_ratio(fii)
    out["poi_fii_total_net_ratio"] = total_net_ratio(fii)
    out["poi_dii_fut_net_ratio"] = fut_net_ratio(dii)
    out["poi_pro_fut_net_ratio"] = fut_net_ratio(pro)
    out["poi_client_fut_net_ratio"] = fut_net_ratio(cli)
    tot = df[df["Client Type"].str.upper() == "TOTAL"]
    out["poi_total_fut_net_ratio"] = fut_net_ratio(tot) if not tot.empty else np.nan
    return out


def compute_participant_features(trade_date: pd.Timestamp,
                                 trading_calendar: pd.DatetimeIndex,
                                 refresh: bool = False) -> dict:
    """Participant positioning plus 5d/21d changes (uses prior trading dates)."""
    d = pd.Timestamp(trade_date).normalize()
    cur = _participant_levels(d, refresh=refresh)
    out = dict(cur)
    if cur["poi_available"] == 0:
        return out
    cal = trading_calendar[trading_calendar <= d]
    for lag, tag in [(5, "5"), (21, "21")]:
        if len(cal) > lag:
            prev_d = cal[-1 - lag]
            prev = _participant_levels(prev_d, refresh=refresh)
            if prev["poi_available"] == 1:
                out[f"poi_fii_fut_net_chg{tag}"] = cur["poi_fii_fut_net_ratio"] - prev["poi_fii_fut_net_ratio"]
                out[f"poi_fii_opt_bullish_chg{tag}"] = cur["poi_fii_opt_bullish_ratio"] - prev["poi_fii_opt_bullish_ratio"]
                out[f"poi_fii_total_net_chg{tag}"] = cur["poi_fii_total_net_ratio"] - prev["poi_fii_total_net_ratio"]
                out[f"poi_dii_fut_net_chg{tag}"] = cur["poi_dii_fut_net_ratio"] - prev["poi_dii_fut_net_ratio"]
    return out


# --------------------------------------------------------------------------
# FII / DII cash flows
# --------------------------------------------------------------------------
def build_flow_features(refresh: bool = False) -> pd.DataFrame:
    """Daily FPI (foreign) and 2026 FII/DII cash flow features."""
    FLOW_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache_raw = IMPROVED_DIR / "fpi_daily_cache.csv"
    if FLOW_FEATURES_PATH.exists() and not refresh:
        return pd.read_csv(FLOW_FEATURES_PATH, index_col=0, parse_dates=True)

    # NSDL daily FPI flows via TIGZIG free CSV
    if cache_raw.exists() and not refresh:
        fpi = pd.read_csv(cache_raw, parse_dates=["trading_date"])
    else:
        r = _retry_get("https://api.tigzig.com/downloads/tremor_india_fpi_daily.csv", timeout=40)
        if r is None:
            fpi = pd.DataFrame(columns=["trading_date", "equity_net_inr_crore"])
        else:
            fpi = pd.read_csv(io.StringIO(r.text))
            fpi["trading_date"] = pd.to_datetime(fpi["trading_date"], errors="coerce")
            fpi.to_csv(cache_raw, index=False)
    feats = pd.DataFrame(index=pd.DatetimeIndex([], name="timestamps"))
    if len(fpi):
        s = (fpi.dropna(subset=["trading_date"])
             .set_index("trading_date")["equity_net_inr_crore"]
             .astype(float).sort_index())
        s = s[~s.index.duplicated(keep="last")]
        # calendar daily reindex to smooth gaps, but sums over trading sessions:
        # shift by 1 day to avoid using same-day evening flow at close? FPI data
        # is published next day, so lag by one trading day when used later.
        daily = pd.DataFrame(index=s.index)
        daily["flow_fpi_net_1d"] = s
        daily["flow_fpi_net_5d"] = s.rolling(5, min_periods=1).sum()
        daily["flow_fpi_net_21d"] = s.rolling(21, min_periods=5).sum()
        hist = daily["flow_fpi_net_21d"].rolling(252, min_periods=40)
        daily["flow_fpi_net_21d_z"] = (
            (daily["flow_fpi_net_21d"] - hist.mean()) / (hist.std() + 1e-9))
        hist5 = daily["flow_fpi_net_5d"].rolling(252, min_periods=40)
        daily["flow_fpi_net_5d_z"] = (
            (daily["flow_fpi_net_5d"] - hist5.mean()) / (hist5.std() + 1e-9))
        feats = daily

    # 2026 FII/DII provisional cash data (ChartMine open-data CSV)
    try:
        r2 = _retry_get("https://chartmine.ai/open-data/files/fii-dii-daily.csv", timeout=30)
        if r2 is not None:
            fd = pd.read_csv(io.StringIO(r2.text))
            fd["date"] = pd.to_datetime(fd["date"], errors="coerce")
            fd = fd.dropna(subset=["date"]).set_index("date").sort_index()
            extra = pd.DataFrame(index=fd.index)
            extra["flow_fii_cash_net_1d"] = fd["fii_net_cr"].astype(float)
            extra["flow_dii_cash_net_1d"] = fd["dii_net_cr"].astype(float)
            extra["flow_fii_cash_net_5d"] = extra["flow_fii_cash_net_1d"].rolling(5, min_periods=1).sum()
            extra["flow_dii_cash_net_5d"] = extra["flow_dii_cash_net_1d"].rolling(5, min_periods=1).sum()
            extra["flow_fii_cash_net_21d"] = extra["flow_fii_cash_net_1d"].rolling(21, min_periods=5).sum()
            extra["flow_dii_cash_net_21d"] = extra["flow_dii_cash_net_1d"].rolling(21, min_periods=5).sum()
            feats = feats.join(extra, how="outer")
    except Exception:
        pass

    for c in FLOW_FEATURES:
        if c not in feats.columns:
            feats[c] = np.nan
    feats.index.name = "timestamps"
    feats.sort_index().to_csv(FLOW_FEATURES_PATH)
    return feats[FLOW_FEATURES]


# --------------------------------------------------------------------------
# Batch builders
# --------------------------------------------------------------------------
def build_derivatives_features(dates: list[pd.Timestamp], nifty: pd.DataFrame,
                               refresh: bool = False, max_workers: int = 8) -> pd.DataFrame:
    """Fetch bhavcopy for dates and compute option/futures features."""
    DERIV_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    uniq = sorted({pd.Timestamp(d).normalize() for d in dates})
    if DERIV_FEATURES_PATH.exists() and not refresh:
        cached = pd.read_csv(DERIV_FEATURES_PATH, index_col=0, parse_dates=True)
        missing = [d for d in uniq if d not in cached.index]
        if not missing:
            return cached
    else:
        cached = pd.DataFrame(index=pd.DatetimeIndex([], name="timestamps"))

    # parallel download of bhavcopy files
    def _dl(d):
        fetch_bhavcopy_nifty(d, refresh=refresh)
        return d

    todo = [d for d in uniq if not (DERIV_CACHE / f"nifty_{d.date().isoformat()}.csv").exists()]
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(_dl, todo))

    rows = []
    for d in uniq:
        spot = nifty["close"].asof(d) if d in nifty.index else np.nan
        if d in nifty.index:
            spot = float(nifty.loc[d, "close"])
        else:
            spot = float(nifty["close"].reindex(nifty.index.union([d])).ffill().loc[d])
        f = compute_option_features(d, spot)
        rows.append({"timestamps": d, **f})
    new = pd.DataFrame(rows).set_index("timestamps")
    if len(cached):
        out = cached.combine_first(new) if set(cached.index) != set(new.index) else new
        out = new.combine_first(cached)
    else:
        out = new
    out = out.sort_index()
    out.index.name = "timestamps"
    out.to_csv(DERIV_FEATURES_PATH)
    return out


def build_participant_features(dates: list[pd.Timestamp], trading_calendar: pd.DatetimeIndex,
                               refresh: bool = False, max_workers: int = 8) -> pd.DataFrame:
    POI_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    uniq = sorted({pd.Timestamp(d).normalize() for d in dates})
    cached = pd.DataFrame()
    if POI_FEATURES_PATH.exists() and not refresh:
        cached = pd.read_csv(POI_FEATURES_PATH, index_col=0, parse_dates=True)
        missing = [d for d in uniq if d not in cached.index]
        if not missing:
            return cached
    elif POI_FEATURES_PATH.exists():
        cached = pd.read_csv(POI_FEATURES_PATH, index_col=0, parse_dates=True)

    needed = set()
    cal = pd.DatetimeIndex(trading_calendar).sort_values()
    for d in uniq:
        needed.add(d)
        pos = cal.searchsorted(d, side="right") - 1
        if pos >= 0:
            for lag in (5, 21):
                if pos - lag >= 0:
                    needed.add(cal[pos - lag])
    needed = sorted(needed)

    def _dl(d):
        fetch_participant_oi(d, refresh=refresh)
        return d

    todo = [d for d in needed if not (POI_CACHE / f"poi_{d.date().isoformat()}.csv").exists()]
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(_dl, todo))

    rows = []
    for d in uniq:
        f = compute_participant_features(d, cal, refresh=refresh)
        rows.append({"timestamps": d, **f})
    new = pd.DataFrame(rows).set_index("timestamps").sort_index()
    out = new.combine_first(cached) if len(cached) else new
    out = out.sort_index()
    out.index.name = "timestamps"
    out.to_csv(POI_FEATURES_PATH)
    return out
