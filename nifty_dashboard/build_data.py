"""Generate the complete dashboard dataset (static/data.json).

Run from the repository root:
    python -m nifty_dashboard.build_data
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_improve import ANALYSIS_DIR, IMPROVED_DIR
from nifty_improve.breadth import BREADTH_FEATURES
from nifty_improve.data import (
    build_sector_data,
    load_nifty_daily,
)
from nifty_improve.derivatives import (
    fetch_bhavcopy_nifty,
    fetch_participant_oi,
)
from nifty_improve.features import (
    feature_columns,
    build_feature_frame,
    load_market_bundle,
)
from nifty_improve.modeling import RidgeModel, ramp_adjust
from nifty_improve.news import HEADLINES_PATH, NEWS_DAILY_PATH
from nifty_improve.probabilistic import (
    MODEL_WEIGHT,
    evaluate_probabilistic,
    live_distribution,
)
from nifty_improve.stock_aggregation import build_live_constituent_block
from nifty_v2_backtest import build_v2_meta

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

DASH_DIR = Path(__file__).resolve().parent
STATIC_DIR = DASH_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = STATIC_DIR / "data.json"


def _num(x, nd=4):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _pct(x, nd=2):
    return _num(x * 100.0, nd)


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return pd.Timestamp(obj).strftime("%Y-%m-%d")
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else round(obj, 5)
    return obj


def _records(df: pd.DataFrame, date_col: str | None = None):
    out = df.copy()
    if date_col and date_col in out.columns:
        out[date_col] = pd.to_datetime(out[date_col]).dt.strftime("%Y-%m-%d")
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(_num)
    return out.to_dict(orient="records")


NEWS_LLM_DIR = IMPROVED_DIR / "news_llm"

# Live active-factor / news monitor metadata: id -> (label, group, format)
FACTOR_META = {
    "news_sent_5d": ("News sentiment 5d (lexicon)", "News", "num"),
    "news_sent_3d": ("News sentiment 3d (lexicon)", "News", "num"),
    "news_sent": ("News sentiment daily (lexicon)", "News", "num"),
    "news_pos_ratio": ("News positive-hit ratio", "News", "num"),
    "news_count_rel": ("News volume vs 21d avg", "News", "num"),
    "llm_sent": ("LLM news sentiment daily", "LLM News", "num"),
    "llm_sent_5d": ("LLM news sentiment 5d", "LLM News", "num"),
    "llm_sent_21d": ("LLM news sentiment 21d", "LLM News", "num"),
    "llm_rel_count": ("LLM relevant-headline count", "LLM News", "num"),
    "llm_rel_sent_5d": ("LLM relevant sentiment 5d", "LLM News", "num"),
    "vix_chg1": ("India VIX 1d change", "Volatility", "pct"),
    "vix_chg5": ("India VIX 5d change", "Volatility", "pct"),
    "vix_pct": ("India VIX percentile", "Volatility", "pct"),
    "vol_ratio": ("Realised vol ratio (21d / 252d median)", "Volatility", "num"),
    "spx_ret21": ("S&P 500 21d return", "Global", "pct"),
    "usdinr_ret21": ("USD/INR 21d return", "Global", "pct"),
    "crude_ret21": ("Crude 21d return", "Global", "pct"),
    "alt_us5y_chg21": ("US 5Y yield 21d change", "Global", "pp"),
    "alt_asia_ret5": ("Asia equities 5d return", "Global", "pct"),
    "alt_usvix_chg5": ("US VIX 5d change", "Global", "pct"),
    "alt_vix_ratio": ("log(India VIX / US VIX)", "Global", "num"),
    "alt_vvix_z": ("VVIX z-score", "Global", "num"),
    "opt_pcr_oi_near": ("Nifty option PCR (near expiry)", "Options", "num"),
    "opt_atm_iv": ("ATM implied volatility", "Options", "pct"),
    "opt_iv_skew": ("Put-call IV skew", "Options", "pct"),
    "opt_iv_term": ("IV term structure", "Options", "pct"),
    "fut_basis_ann": ("Nifty futures basis (annualised)", "Options", "pct"),
    "opt_put_oi_chg_pct": ("Put OI change", "Options", "pct"),
    "opt2_iv_minus_rv": ("Option IV minus realised vol", "Options", "pct"),
    "opt2_gex_proxy": ("Option gamma exposure proxy", "Options", "num"),
    "poi_fii_fut_net_ratio": ("FII index-futures net ratio", "Positioning", "num"),
    "poi_fii_fut_net_chg5": ("FII futures net 5d change", "Positioning", "num"),
    "flow_fpi_net_21d_z": ("FPI 21d flow z-score", "Flows", "num"),
    "flow_fpi_net_1d": ("FPI 1d net flow", "Flows", "crore"),
    "flow_dii_cash_net_1d": ("DII cash net 1d", "Flows", "crore"),
    "flow_fii_cash_net_1d": ("FII cash net 1d", "Flows", "crore"),
    "breadth_net_adv_dec": ("Breadth net advance-decline", "Breadth", "num"),
    "breadth_pct_above_50dma": ("Breadth above 50-DMA", "Breadth", "pct"),
    "breadth_above_50_chg5": ("Breadth above 50-DMA 5d change", "Breadth", "pct"),
    "breadth_dispersion21": ("Cross-sectional dispersion 21d", "Breadth", "pct"),
    "midcap_rs21": ("Midcap 50 21d relative strength", "Breadth", "pct"),
    "cbreadth_cap_concentration": ("Constituent weight HHI", "Breadth", "num"),
    "cbreadth_eq_vs_cap_21": ("Equal vs cap-weight 21d", "Breadth", "pct"),
    "cbreadth_up_vol_ratio21": ("Up/down volume ratio (log)", "Breadth", "num"),
    "etf_nbees_flow21": ("NIFTYBEES signed flow proxy 21d", "ETFs", "num"),
    "etf_nbees_turnover_z21": ("NIFTYBEES turnover z-score", "ETFs", "num"),
    "sfut_oi_chg_breadth": ("Stock futures OI-increase breadth", "Stock F&O", "pct"),
    "sfut_basis_med_ann": ("Stock futures median basis (ann.)", "Stock F&O", "pct"),
    "trend_dist": ("Distance vs 200-DMA", "Trend", "pct"),
    "ret252": ("Trailing 252d drift (annualised)", "Trend", "pct_ann"),
    "mom21_z": ("21d momentum z-score", "Trend", "num"),
    "rsi_c": ("RSI centred (RSI-50)/50", "Trend", "num"),
}


def _impact_lookup() -> dict:
    fp = NEWS_LLM_DIR / "news_factor_impact.csv"
    if not fp.exists():
        return {}
    try:
        df = pd.read_csv(fp)
        df = df[df["period"] == "eval"]
        out = {}
        for r in df.itertuples():
            d = out.setdefault(str(r.feature), {
                "group": r.group, "rank_ic": {}, "pearson_ic": {}, "high_low_pct": {}})
            h = str(int(r.horizon))
            d["rank_ic"][h] = _num(r.rank_ic, 4)
            d["pearson_ic"][h] = _num(r.pearson_ic, 4)
            d["high_low_pct"][h] = _num(r.high_low_pct, 3)
        return out
    except Exception:
        return {}


def build_active_factor_block(features: pd.DataFrame, impact_lookup: dict) -> list:
    if features is None or features.empty:
        return []
    last = features.iloc[-1]
    prev = features.iloc[-2] if len(features) > 1 else last
    prev5 = features.iloc[-6] if len(features) > 5 else last
    rows = []
    for fid, (label, group, fmt) in FACTOR_META.items():
        if fid not in features.columns:
            continue
        try:
            v = float(last.get(fid, np.nan))
        except Exception:
            continue
        if not np.isfinite(v):
            continue
        def diff(other):
            try:
                ov = float(other.get(fid, np.nan))
                return _num(v - ov, 5) if np.isfinite(ov) else None
            except Exception:
                return None
        imp = impact_lookup.get(fid, {})
        rows.append({
            "id": fid, "label": label, "group": group, "format": fmt,
            "value": _num(v, 5), "chg_1d": diff(prev), "chg_5d": diff(prev5),
            "rank_ic": imp.get("rank_ic", {}), "high_low_pct": imp.get("high_low_pct", {}),
        })
    return rows


# ---------------------------------------------------------------------------
# Probabilistic forecast
# ---------------------------------------------------------------------------
def _forecast_origin(dates: pd.DatetimeIndex, fallback: pd.Timestamp) -> pd.Timestamp:
    """Infer forecast origin date = previous business day before first forecast bar."""
    try:
        first = pd.Timestamp(pd.DatetimeIndex(dates)[0]).normalize()
        prev = pd.bdate_range(end=first, periods=2)
        if len(prev) >= 2:
            return prev[0]
    except Exception:
        pass
    return fallback


def build_forecast_block(nifty, features, meta, v2f, last_close):
    last_date = nifty.index[-1]
    tech = feature_columns(["tech"])
    macro = feature_columns(["macro"])
    breadth = feature_columns(["breadth"])
    options = feature_columns(["options"])
    part = feature_columns(["participant"])
    spred = ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel"]
    close = nifty["close"]

    def _origin_close(origin):
        try:
            return float(close.loc[:origin].iloc[-1])
        except Exception:
            return float(last_close)

    def _origin_features(origin):
        try:
            if origin in features.index:
                return features.loc[origin]
        except Exception:
            pass
        return features.iloc[-1]

    def z_pool(variant, h, origin):
        from nifty_improve.probabilistic import _clean_residual_frame
        df = _clean_residual_frame(meta, v2f, variant, h)
        df = df[df["end_date"] <= origin]
        return df["z"].to_numpy(float)

    # 3-month base path and V2 residual ensemble adjustment (at its own origin)
    f63 = pd.read_csv(IMPROVED_DIR / "live" / "forecast_63d.csv", parse_dates=["date"])
    dates63 = pd.DatetimeIndex(f63["date"])
    origin63 = _forecast_origin(dates63, last_date)
    close63 = _origin_close(origin63)
    feat63 = _origin_features(origin63)
    z63 = z_pool("ens_resid", 63, origin63)
    tr = meta.copy()
    tr["end_date"] = pd.to_datetime(tr["end_date"])
    tr = tr[tr["end_date"] <= origin63]
    cols_brd = tech + macro + breadth + spred + ["h"]
    cols_opt = tech + macro + options + breadth + part + spred + ["h"]
    row63 = {}
    for c in set(cols_brd + cols_opt):
        row63[c] = float(feat63.get(c, 0.0))
    row63["h"] = 63
    live_df = pd.DataFrame([row63])
    resid_brd_model = RidgeModel(lam=25.0).fit(tr, tr["residual_gated"].to_numpy(float), cols_brd)
    resid_opt_model = RidgeModel(lam=25.0).fit(tr, tr["residual_gated"].to_numpy(float), cols_opt)
    r_brd = float(resid_brd_model.predict(live_df[cols_brd])[0])
    r_opt = float(resid_opt_model.predict(live_df[cols_opt])[0])
    delta63 = 0.5 * (np.clip(r_brd, -0.12, 0.12) + np.clip(0.5 * r_opt, -0.12, 0.12))
    gated63 = f63["nifty_gated"].to_numpy(float)
    central63 = ramp_adjust(gated63, close63, float(delta63))

    f21 = pd.read_csv(IMPROVED_DIR / "v2" / "live" / "v2_forecast_21d.csv", parse_dates=["date"])
    f30 = pd.read_csv(IMPROVED_DIR / "v2" / "live" / "v2_forecast_dec_jan.csv", parse_dates=["date"])
    dates21 = pd.DatetimeIndex(f21["date"])
    central21 = f21["nifty_v2_hedge"].to_numpy(float)
    origin21 = _forecast_origin(dates21, last_date)
    close21 = _origin_close(origin21)
    feat21 = _origin_features(origin21)
    z21 = z_pool("hedge_1m", 21, origin21)
    vol21_21 = max(float(feat21["vol21"]), 1e-5)

    dates30 = pd.DatetimeIndex(f30["date"])
    central30 = f30["nifty_v2_hedge"].to_numpy(float)
    origin30 = _forecast_origin(dates30, last_date)
    close30 = _origin_close(origin30)
    feat30 = _origin_features(origin30)
    z30 = z_pool("hedge_1m", 21, origin30)
    vol21_30 = max(float(feat30["vol21"]), 1e-5)

    def clim_returns(h, origin):
        c = close.loc[:origin]
        lc = np.log(c)
        return (lc - lc.shift(h)).dropna().to_numpy(float)

    horizons = {}

    def add_horizon(key, label, short_label, dates, central, zpool, model_note,
                    origin, origin_close, vol21):
        h = len(central)
        dist = live_distribution(
            central, pd.DatetimeIndex(dates), origin_close, vol21, zpool,
            clim_returns=clim_returns(h, origin), model_weight=MODEL_WEIGHT)
        dist.update({
            "key": key, "label": label, "short_label": short_label,
            "end_date": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
            "start_date": pd.Timestamp(dates[0]).strftime("%Y-%m-%d"),
            "model_note": model_note,
            "origin_date": pd.Timestamp(origin).strftime("%Y-%m-%d"),
            "origin_close": origin_close,
        })
        # scenarios with price ranges and probabilities
        thr = dist["threshold_pct"] / 100.0
        q = dist["quantiles_price"]
        dist["scenarios"] = [
            {"name": "Bear", "prob": dist["scenario_probs"]["bear"],
             "range": f"worse than -{thr*100:.1f}%",
             "target": q["p10"], "return_pct": dist["quantiles_return_pct"]["p10"],
             "color": "red"},
            {"name": "Base", "prob": dist["scenario_probs"]["base"],
             "range": f"-{thr*100:.1f}% to +{thr*100:.1f}%",
             "target": q["p50"], "return_pct": dist["quantiles_return_pct"]["p50"],
             "color": "blue"},
            {"name": "Bull", "prob": dist["scenario_probs"]["bull"],
             "range": f"better than +{thr*100:.1f}%",
             "target": q["p90"], "return_pct": dist["quantiles_return_pct"]["p90"],
             "color": "green"},
        ]
        horizons[key] = dist

    add_horizon("5d", "Next 5 trading days", "5D", dates21[:5], central21[:5], z21,
                "V2 adaptive hedge path, first 5 sessions; residual distribution scaled from 21d calibration.",
                origin21, close21, vol21_21)
    add_horizon("1m", "Next 1 month (21 sessions)", "1M", dates21, central21, z21,
                "V2 adaptive hedge (recommended 1-month model) + 25% model / 75% climatology mixture.",
                origin21, close21, vol21_21)

    def _last_bday_of_month(ts):
        ts = pd.Timestamp(ts)
        start = ts.to_period("M").to_timestamp()
        end = ts.to_period("M").to_timestamp("M")
        bd = pd.bdate_range(start=start, end=end)
        return bd[-1] if len(bd) else end

    cur_month_end = _last_bday_of_month(origin30)
    next_month_end = _last_bday_of_month((origin30.to_period("M") + 1).to_timestamp())
    dec_mask = dates30 <= cur_month_end
    jan_mask = (dates30 > cur_month_end) & (dates30 <= next_month_end)
    if not jan_mask.any():
        jan_mask = dates30 > cur_month_end
    cur_label = cur_month_end.strftime("%B")
    next_label = next_month_end.strftime("%B")
    add_horizon("dec_end", f"Till {cur_label} end ({cur_month_end.strftime('%d %b %Y')})",
                f"{cur_month_end.strftime('%b').upper()} END",
                dates30[dec_mask], central30[dec_mask], z30,
                f"V2 adaptive hedge path sliced to {cur_label} end; distribution horizon-scaled to remaining business days.",
                origin30, close30, vol21_30)
    add_horizon("jan_end", f"Till {next_label} end ({next_month_end.strftime('%d %b %Y')})",
                f"{next_month_end.strftime('%b').upper()} END",
                dates30[jan_mask], central30[jan_mask], z30,
                f"V2 adaptive hedge extended to {next_label} end; horizon beyond validated 21 sessions, wider uncertainty.",
                origin30, close30, vol21_30)
    add_horizon("3m", "Next 3 months (63 sessions)", "3M", dates63, central63, z63,
                "V2 residual ensemble on gated overlay (options+breadth+participant residual stack) + probability mixture.",
                origin63, close63, max(float(feat63["vol21"]), 1e-5))
    return horizons, {
        "63d_delta": float(delta63), "r_brd": r_brd, "r_opt": r_opt,
        "central63": central63, "dates63": dates63,
        "central21": central21, "dates21": dates21,
        "origin21": origin21, "origin30": origin30, "origin63": origin63,
    }


# ---------------------------------------------------------------------------
# Signals / conditional evidence
# ---------------------------------------------------------------------------
def _conditional_stats(values, fwd_series, mask):
    v = np.asarray(values, dtype=float)
    r = fwd_series.reindex(values.index if hasattr(values, "index") else None)
    return None


def _stats_from_mask(fwd: pd.Series, mask: pd.Series):
    s = fwd[mask].dropna()
    if len(s) == 0:
        return None
    return {
        "n": int(len(s)),
        "mean_pct": _num(s.mean() * 100, 2),
        "median_pct": _num(s.median() * 100, 2),
        "prob_up": _num((s > 0).mean() * 100, 1),
        "p10_pct": _num(s.quantile(0.10) * 100, 2),
        "p90_pct": _num(s.quantile(0.90) * 100, 2),
        "std_pct": _num(s.std() * 100, 2),
    }


def build_signals(nifty, features, meta, last_feat):
    close = nifty["close"]
    fwd = {h: (close.shift(-h) / close - 1.0) for h in (5, 21, 63)}
    signals = []

    def add_daily_signal(sid, name, category, col, description, how_to_use, states, source_note, fmt="num"):
        values = features[col].reindex(nifty.index)
        live_val = float(last_feat.get(col, np.nan))
        hstats = {}
        live_state = None
        for h in (5, 21, 63):
            all_stats = _stats_from_mask(fwd[h], pd.Series(True, index=nifty.index))
            st = {}
            for state_name, cond in states.items():
                mask = cond(values)
                stats = _stats_from_mask(fwd[h], mask)
                if stats is not None:
                    st[state_name] = stats
                    if live_val == live_val and bool(cond(pd.Series([live_val])).iloc[0]):
                        live_state = state_name
            hstats[str(h)] = {"baseline": all_stats, "states": st}
        # fallback live state from first state labels thresholds? set first if None
        if live_state is None and hstats.get("21", {}).get("states"):
            live_state = next(iter(hstats["21"]["states"].keys()))
        signals.append({
            "id": sid, "name": name, "category": category, "kind": "daily",
            "live_value": _num(live_val, 4), "live_state": live_state, "format": fmt,
            "description": description, "how_to_use": how_to_use,
            "source": source_note, "horizons": hstats,
        })

    def add_meta_signal(sid, name, category, col, description, how_to_use, states,
                        valid_mask_col=None, source_note="", fmt="num"):
        m = meta.copy()
        m["end_date"] = pd.to_datetime(m["end_date"])
        m = m[m["end_date"] <= nifty.index[-1]]
        if valid_mask_col and valid_mask_col in m.columns:
            m = m[m[valid_mask_col] > 0.5]
        values = pd.to_numeric(m[col], errors="coerce")
        live_val = float(last_feat.get(col, np.nan))
        hstats = {}
        live_state = None
        for h in (21, 63):
            sub = m[m["h"] == h].copy()
            if len(sub) == 0:
                continue
            sub["fwd"] = (np.exp(sub["r_actual"].astype(float)) - 1.0)
            all_stats = _stats_from_mask(sub["fwd"], pd.Series(True, index=sub.index))
            st = {}
            for state_name, cond in states.items():
                mask = cond(pd.to_numeric(sub[col], errors="coerce"))
                stats = _stats_from_mask(sub["fwd"], mask)
                if stats is not None:
                    st[state_name] = stats
                    if live_val == live_val and bool(cond(pd.Series([live_val])).iloc[0]):
                        live_state = state_name
            hstats[str(h)] = {"baseline": all_stats, "states": st}
        if live_state is None and hstats.get("21", {}).get("states"):
            live_state = next(iter(hstats["21"]["states"].keys()))
        signals.append({
            "id": sid, "name": name, "category": category, "kind": "origins",
            "live_value": _num(live_val, 4), "live_state": live_state, "format": fmt,
            "description": description, "how_to_use": how_to_use,
            "source": source_note or "Walk-forward origin sample (2018-2026 + dev where available)",
            "horizons": hstats,
        })

    # daily signals
    add_daily_signal(
        "trend_200", "Trend: Close vs 200-DMA", "Trend", "trend_dist",
        "Distance of Nifty close from its 200-day simple moving average.",
        "Trend-following historically works in persistent low-vol uptrends; below 200-DMA raises downside tail risk but has also shown higher rebound odds.",
        {"Above 200-DMA": lambda s: s > 0, "Below 200-DMA": lambda s: s <= 0},
        "Daily Nifty prices (2007-2026)", fmt="pct")
    add_daily_signal(
        "vix_pct", "India VIX percentile", "Volatility", "vix_pct",
        "Percentile rank of India VIX within its trailing 252-day range.",
        "High VIX (>80th percentile) has historically been a contrarian fear gauge with better forward odds and shallower downside quantiles; low VIX can precede complacency/vol expansion.",
        {"High fear (>80th pct)": lambda s: s > 0.80, "Normal": lambda s: (s >= 0.20) & (s <= 0.80),
         "Low complacency (<20th pct)": lambda s: s < 0.20},
        "India VIX daily close, trailing percentile", fmt="pct")
    add_daily_signal(
        "breadth_50", "Nifty 50 breadth above 50-DMA", "Breadth", "breadth_pct_above_50dma",
        "Share of Nifty 50 constituents trading above their 50-day moving average.",
        "Broad participation (>70%) supports trend continuation; weak breadth (<30%) often coincides with oversold rebound potential or persistent downtrends.",
        {"Strong (>70%)": lambda s: s > 0.70, "Mixed": lambda s: (s >= 0.30) & (s <= 0.70),
         "Weak (<30%)": lambda s: s < 0.30},
        "Nifty 50 constituent closes via Yahoo Finance", fmt="pct")
    add_daily_signal(
        "breadth_thrust", "Breadth thrust (5d change)", "Breadth", "breadth_above_50_chg5",
        "5-day change in the share of Nifty 50 stocks above 50-DMA.",
        "Positive thrust indicates improving participation and often precedes momentum continuation; negative thrust flags deterioration.",
        {"Rising (>0)": lambda s: s > 0.02, "Flat (-2% to +2%)": lambda s: (s >= -0.02) & (s <= 0.02),
         "Falling (<-2%)": lambda s: s < -0.02},
        "Nifty 50 constituent closes", fmt="pct")
    add_daily_signal(
        "mom63", "63-day momentum z-score", "Trend", "mom63_z",
        "63-day price momentum normalised by volatility.",
        "Positive momentum regimes tend to persist but are prone to mean reversion when crowded; negative momentum marks oversold/rebound zones.",
        {"Strong up (>0.5)": lambda s: s > 0.5, "Neutral": lambda s: (s >= -0.5) & (s <= 0.5),
         "Down (<-0.5)": lambda s: s < -0.5},
        "Daily Nifty prices")
    add_daily_signal(
        "news_sent5", "News sentiment (5-day)", "News", "news_sent_5d",
        "Average finance-lexicon sentiment of Nifty/Sensex headlines over 5 days (lagged one trading day).",
        "Extreme positive sentiment has historically been a contrarian fade at 1-3 months; negative sentiment can mark capitulation zones. Weak alone, useful as a risk/regime overlay.",
        {"Positive (top quintile)": lambda s: s > 0.10, "Neutral": lambda s: (s >= -0.10) & (s <= 0.10),
         "Negative (<-0.10)": lambda s: s < -0.10},
        "Google News RSS headlines (20k+ scored, 2012-2026)")
    if "llm_sent_21d" in features.columns and float(features["llm_sent_21d"].abs().sum()) > 0:
        add_daily_signal(
            "llm_news", "LLM news sentiment (21-day)", "News", "llm_sent_21d",
            "21-day average point-in-time LLM sentiment score of Nifty/Sensex headlines (OpenCode Go Claude Haiku 5.5), lagged one trading day.",
            "News sentiment is contrarian at 1-3 months in the 2018-2026 walk-forward test: very positive sentiment has historically faded and very negative sentiment marked capitulation zones. Stronger at 21-63 days than 1 day, and not a standalone trading signal.",
            {"Positive (>0.025)": lambda s: s > 0.025, "Neutral": lambda s: (s >= -0.025) & (s <= 0.025),
             "Negative (<-0.025)": lambda s: s < -0.025},
            "OpenCode Go LLM-scored headlines (20,526 headlines 2012-2026), lagged 1 trading day")
    add_daily_signal(
        "fpi_flow", "FPI 21-day flow z-score", "Flows", "flow_fpi_net_21d_z",
        "Z-score of 21-day cumulative NSDL foreign portfolio equity net flows.",
        "Heavy foreign selling (negative z) often precedes rebound risk; heavy buying can indicate crowding. Flows are lagged one day.",
        {"Heavy selling (z<-1)": lambda s: s < -1.0, "Neutral": lambda s: (s >= -1.0) & (s <= 1.0),
         "Heavy buying (z>1)": lambda s: s > 1.0},
        "NSDL daily FPI flows via TIGZIG CSV, lagged 1 trading day")
    add_daily_signal(
        "midcap_rs", "Midcap relative strength (21d)", "Breadth", "midcap_rs21",
        "21-day return of Nifty Midcap 50 minus Nifty 50.",
        "Positive relative strength signals risk appetite and broadening; negative signals defensive rotation.",
        {"Outperforming (>0)": lambda s: s > 0, "Underperforming (<=0)": lambda s: s <= 0},
        "Nifty Midcap 50 (^NSEMDCP50) vs Nifty 50", fmt="pct")
    add_daily_signal(
        "vol_ratio", "Realised volatility ratio", "Volatility", "vol_ratio",
        "21-day realised volatility divided by its trailing 252-day median.",
        "High vol ratio (>1.25) marks stress/regime shift; low (<0.75) marks calm compounding conditions.",
        {"High (>1.25)": lambda s: s > 1.25, "Normal": lambda s: (s >= 0.75) & (s <= 1.25),
         "Low (<0.75)": lambda s: s < 0.75},
        "Daily Nifty returns")
    add_daily_signal(
        "rsi14", "RSI (14) regime", "Trend", "rsi_c",
        "14-day RSI centred at zero ((RSI-50)/50).",
        "Overbought (>0.4) vs oversold (<-0.4) conditions; works best combined with trend and volatility state.",
        {"Overbought (>0.4)": lambda s: s > 0.4, "Neutral": lambda s: (s >= -0.4) & (s <= 0.4),
         "Oversold (<-0.4)": lambda s: s < -0.4},
        "Daily Nifty prices")

    # origin-sparse derivatives/positioning signals
    add_meta_signal(
        "opt_pcr", "Option PCR (nearest expiry)", "Options", "opt_pcr_oi_near",
        "Put/call open-interest ratio for the nearest Nifty option expiry.",
        "Very high PCR indicates heavy put positioning/fear (contrarian bounce potential); low PCR signals call-heavy optimism (fragile).",
        {"High (>1.2, put-heavy)": lambda s: s > 1.2, "Neutral (0.8-1.2)": lambda s: (s >= 0.8) & (s <= 1.2),
         "Low (<0.8, call-heavy)": lambda s: s < 0.8},
        source_note="NSE F&O bhavcopy option chain, nearest expiry", fmt="num")
    add_meta_signal(
        "opt_iv_skew", "Put-call IV skew", "Options", "opt_iv_skew",
        "3% OTM put implied volatility minus 3% OTM call implied volatility.",
        "Steep put skew = hedging/fear (historically contrarian positive for forward returns); low/negative skew = complacency/call chasing.",
        {"High put skew (>0.05)": lambda s: s > 0.05, "Normal": lambda s: (s >= 0.01) & (s <= 0.05),
         "Low (<0.01)": lambda s: s < 0.01},
        source_note="NSE bhavcopy option chain, Black-Scholes IV", fmt="pct")
    add_meta_signal(
        "opt_atm_iv", "ATM implied volatility", "Options", "opt_atm_iv",
        "Average implied volatility of at-the-money nearest-expiry call and put.",
        "High implied vol = stress/fear, wider expected range and often better forward rebound odds; low IV = calm regime.",
        {"High (>20%)": lambda s: s > 0.20, "Normal (12-20%)": lambda s: (s >= 0.12) & (s <= 0.20),
         "Low (<12%)": lambda s: s < 0.12},
        source_note="NSE bhavcopy option chain, Black-Scholes IV", fmt="pct")
    add_meta_signal(
        "fii_fut", "FII index-futures net position", "Positioning", "poi_fii_fut_net_ratio",
        "FII gross futures long minus short, divided by total FII index-futures open interest.",
        "Extreme net short (crowded bearish positioning) can fuel short-covering rallies; extreme net long reflects crowded optimism.",
        {"Net short (<-0.5)": lambda s: s < -0.5, "Neutral": lambda s: (s >= -0.5) & (s <= 0.2),
         "Net long (>0.2)": lambda s: s > 0.2},
        valid_mask_col="poi_available",
        source_note="NSE participant-wise open interest (FII row)")
    add_meta_signal(
        "fii_opt", "FII index-option bullish ratio", "Positioning", "poi_fii_opt_bullish_ratio",
        "(Call long + Put short) minus (Put long + Call short), normalised by total FII option OI.",
        "Positive values indicate bullish FII option positioning; extreme values can be contrarian.",
        {"Bullish (>0.1)": lambda s: s > 0.1, "Neutral": lambda s: (s >= -0.1) & (s <= 0.1),
         "Bearish (<-0.1)": lambda s: s < -0.1},
        valid_mask_col="poi_available",
        source_note="NSE participant-wise open interest")
    add_meta_signal(
        "fut_basis", "Index futures basis (annualised)", "Derivatives", "fut_basis_ann",
        "Annualised premium/discount of the nearest Nifty futures over spot.",
        "High premium = bullish carry/positioning; discount/negative basis = hedging pressure/stress.",
        {"Premium (>3%)": lambda s: s > 0.03, "Normal": lambda s: (s >= -0.01) & (s <= 0.03),
         "Discount (<-1%)": lambda s: s < -0.01},
        source_note="NSE bhavcopy Nifty index futures", fmt="pct")

    # attach definitions & details
    for sig in signals:
        sig["details_id"] = f"signal_{sig['id']}"
    return signals


# ---------------------------------------------------------------------------
# Options, participant OI, breadth, macro, news, backtest
# ---------------------------------------------------------------------------
def build_options_block(nifty, features):
    last_date = nifty.index[-1]
    spot = float(nifty["close"].iloc[-1])
    live = features.iloc[-1]
    out = {
        "spot": spot,
        "near_expiry": None, "next_expiry": None,
        "metrics": {
            "pcr_oi_near": _num(live.get("opt_pcr_oi_near"), 3),
            "pcr_vol_near": _num(live.get("opt_pcr_vol_near"), 3),
            "pcr_oi_all": _num(live.get("opt_pcr_oi_all"), 3),
            "atm_iv": _pct(live.get("opt_atm_iv"), 2),
            "atm_iv_ce": _pct(live.get("opt_atm_iv_ce"), 2),
            "atm_iv_pe": _pct(live.get("opt_atm_iv_pe"), 2),
            "iv_skew": _pct(live.get("opt_iv_skew"), 2),
            "iv_term": _pct(live.get("opt_iv_term"), 2),
            "atm_straddle_pct": _num(live.get("opt_atm_straddle_pct"), 2),
            "max_pain_gap": _pct(live.get("opt_max_pain_gap"), 2),
            "call_wall_dist": _pct(live.get("opt_call_wall_dist"), 2),
            "put_wall_dist": _pct(live.get("opt_put_wall_dist"), 2),
            "call_oi_chg_pct": _pct(live.get("opt_call_oi_chg_pct"), 2),
            "put_oi_chg_pct": _pct(live.get("opt_put_oi_chg_pct"), 2),
            "fut_basis_ann": _pct(live.get("fut_basis_ann"), 2),
            "fut_oi_log": _num(live.get("fut_oi_log"), 2),
            "fut_oi_chg_pct": _pct(live.get("fut_oi_chg_pct"), 2),
            "near_days": _num(live.get("opt_near_days"), 1),
            "expiry_count": _num(live.get("opt_expiry_count"), 0),
        },
        "chain": [], "max_pain_strike": None, "walls": {},
    }
    try:
        bhav = fetch_bhavcopy_nifty(last_date)
    except Exception:
        bhav = pd.DataFrame()
    if bhav is not None and len(bhav):
        opt = bhav[bhav["kind"].isin(["CE", "PE"]) & (bhav["expiry"] > last_date)].copy()
        if len(opt):
            expiries = sorted(opt["expiry"].unique())
            near = pd.Timestamp(expiries[0])
            out["near_expiry"] = near.strftime("%Y-%m-%d")
            out["next_expiry"] = pd.Timestamp(expiries[1]).strftime("%Y-%m-%d") if len(expiries) > 1 else None
            near_df = opt[opt["expiry"] == near]
            ce = near_df[near_df["kind"] == "CE"].set_index("strike")
            pe = near_df[near_df["kind"] == "PE"].set_index("strike")
            strikes = sorted(set(ce.index) | set(pe.index))
            # choose strikes within ±10% of spot
            selected = [k for k in strikes if 0.88 * spot <= k <= 1.12 * spot]
            rows = []
            for k in selected:
                c = ce.loc[k] if k in ce.index else None
                p = pe.loc[k] if k in pe.index else None
                if isinstance(c, pd.DataFrame):
                    c = c.iloc[0]
                if isinstance(p, pd.DataFrame):
                    p = p.iloc[0]

                def val(row, col):
                    return _num(row.get(col), 0) if row is not None else 0

                rows.append({
                    "strike": float(k),
                    "call_oi": val(c, "open_int") or 0,
                    "put_oi": val(p, "open_int") or 0,
                    "call_chg_oi": val(c, "chg_oi") or 0,
                    "put_chg_oi": val(p, "chg_oi") or 0,
                    "call_volume": val(c, "volume") or 0,
                    "put_volume": val(p, "volume") or 0,
                    "call_price": val(c, "close"),
                    "put_price": val(p, "close"),
                })
            out["chain"] = rows
            # max pain & walls
            strikes_all = sorted(set(ce.index) | set(pe.index))
            if strikes_all:
                ce_oi = ce["open_int"].fillna(0)
                pe_oi = pe["open_int"].fillna(0)
                strike_arr = np.array(strikes_all, dtype=float)
                payoff = np.zeros(len(strike_arr))
                for j, k in enumerate(strike_arr):
                    payoff[j] = float(
                        (ce_oi.reindex(strike_arr).fillna(0).to_numpy()
                         * np.maximum(k - strike_arr, 0)).sum()
                        + (pe_oi.reindex(strike_arr).fillna(0).to_numpy()
                           * np.maximum(strike_arr - k, 0)).sum())
                mp = float(strike_arr[int(np.argmin(payoff))])
                out["max_pain_strike"] = mp
                out["walls"] = {
                    "call_wall": float(ce_oi.idxmax()) if ce_oi.max() > 0 else None,
                    "put_wall": float(pe_oi.idxmax()) if pe_oi.max() > 0 else None,
                    "max_pain": mp,
                }
        # futures details
        fut = bhav[bhav["kind"] == "FUT"].sort_values("expiry")
        fut = fut[fut["expiry"] > last_date]
        if len(fut):
            f0 = fut.iloc[0]
            out["futures"] = {
                "expiry": pd.Timestamp(f0["expiry"]).strftime("%Y-%m-%d"),
                "price": _num(f0.get("settle", f0.get("close")), 1),
                "open_interest": _num(f0.get("open_int"), 0),
                "chg_oi": _num(f0.get("chg_oi"), 0),
                "volume": _num(f0.get("volume"), 0),
            }
    # participant table
    try:
        poi = fetch_participant_oi(last_date)
        if poi is not None and len(poi) and "Client Type" in poi.columns:
            rows = []
            for col in poi.columns:
                if col != "Client Type":
                    pass
            wanted = ["Client Type", "Future Index Long", "Future Index Short",
                      "Option Index Call Long", "Option Index Put Long",
                      "Option Index Call Short", "Option Index Put Short",
                      "Total Long Contracts", "Total Short Contracts"]
            for _, r in poi.iterrows():
                rec = {"client_type": str(r["Client Type"]).strip()}
                for col in wanted[1:]:
                    if col in poi.columns:
                        rec[col.lower().replace(" ", "_")] = _num(pd.to_numeric(r[col], errors="coerce"), 0)
                rows.append(rec)
            out["participant_table"] = rows
    except Exception:
        pass
    out["metrics_detail"] = {
        "fii_fut_net_ratio": _num(live.get("poi_fii_fut_net_ratio"), 3),
        "fii_fut_ls_ratio": _num(live.get("poi_fii_fut_ls_ratio"), 3),
        "fii_opt_bullish_ratio": _num(live.get("poi_fii_opt_bullish_ratio"), 3),
        "dii_fut_net_ratio": _num(live.get("poi_dii_fut_net_ratio"), 3),
        "pro_fut_net_ratio": _num(live.get("poi_pro_fut_net_ratio"), 3),
        "client_fut_net_ratio": _num(live.get("poi_client_fut_net_ratio"), 3),
        "fii_fut_chg21": _num(live.get("poi_fii_fut_net_chg21"), 3),
        "fii_opt_bullish_chg21": _num(live.get("poi_fii_opt_bullish_chg21"), 3),
    }
    return out


def build_breadth_macro_block(nifty, features, macro_df, sectors):
    last_feat = features.iloc[-1]
    close = nifty["close"]
    hist_idx = features.index[-180:]
    series = []
    for dt in hist_idx:
        row = features.loc[dt]
        series.append({
            "date": dt.strftime("%Y-%m-%d"),
            "nifty": _num(close.loc[dt], 1),
            "breadth_above_50": _pct(row.get("breadth_pct_above_50dma"), 1),
            "breadth_above_200": _pct(row.get("breadth_pct_above_200dma"), 1),
            "breadth_adv": _pct(row.get("breadth_pct_adv"), 1),
            "breadth_dispersion": _pct(row.get("breadth_dispersion21"), 2),
            "midcap_rs21": _pct(row.get("midcap_rs21"), 2),
            "fpi_flow_z": _num(row.get("flow_fpi_net_21d_z"), 2),
            "vix": _num(row.get("vix"), 2),
            "spx": _num(macro_df.loc[dt, "spx"] if "spx" in macro_df.columns and dt in macro_df.index else None, 1),
            "nasdaq": _num(macro_df.loc[dt, "nasdaq"] if "nasdaq" in macro_df.columns and dt in macro_df.index else None, 1),
            "usdinr": _num(macro_df.loc[dt, "usdinr"] if "usdinr" in macro_df.columns and dt in macro_df.index else None, 2),
            "crude": _num(macro_df.loc[dt, "crude"] if "crude" in macro_df.columns and dt in macro_df.index else None, 2),
            "gold": _num(macro_df.loc[dt, "gold"] if "gold" in macro_df.columns and dt in macro_df.index else None, 2),
            "us10y": _num(macro_df.loc[dt, "us10y"] if "us10y" in macro_df.columns and dt in macro_df.index else None, 2),
            "dxy": _num(macro_df.loc[dt, "dxy"] if "dxy" in macro_df.columns and dt in macro_df.index else None, 2),
        })
    macro_fields = [
        ("vix", "India VIX", "vol"),
        ("spx", "S&P 500", "usd"),
        ("nasdaq", "Nasdaq", "usd"),
        ("usdinr", "USD/INR", "inr"),
        ("crude", "Crude oil", "usd"),
        ("gold", "Gold", "usd"),
        ("us10y", "US 10Y yield", "pct"),
        ("dxy", "Dollar index", "idx"),
    ]
    macro_cards = []
    for col, label, unit in macro_fields:
        if col not in macro_df.columns:
            continue
        s = macro_df[col].dropna()
        if len(s) < 2:
            continue
        val = float(s.iloc[-1])
        chg1 = float(s.pct_change(1).iloc[-1]) if len(s) > 1 else 0
        chg5 = float(s.pct_change(5).iloc[-1]) if len(s) > 5 else 0
        chg21 = float(s.pct_change(21).iloc[-1]) if len(s) > 21 else 0
        if unit == "pct":
            chg1 = float(s.diff().iloc[-1]) / 100.0
            chg5 = float(s.diff(5).iloc[-1]) / 100.0
            chg21 = float(s.diff(21).iloc[-1]) / 100.0
        else:
            chg1 /= 100.0
            chg5 /= 100.0
            chg21 /= 100.0
        macro_cards.append({
            "id": col, "label": label, "value": _num(val, 2), "unit": unit,
            "chg_1d_pct": _num(chg1 * 100, 2), "chg_5d_pct": _num(chg5 * 100, 2),
            "chg_21d_pct": _num(chg21 * 100, 2),
        })
    # breadth cards
    breadth_cards = [
        {"id": "breadth_50", "label": "% above 50-DMA", "value": _pct(last_feat.get("breadth_pct_above_50dma"), 1),
         "threshold_good": 70, "threshold_bad": 30},
        {"id": "breadth_200", "label": "% above 200-DMA", "value": _pct(last_feat.get("breadth_pct_above_200dma"), 1),
         "threshold_good": 70, "threshold_bad": 30},
        {"id": "breadth_20", "label": "% above 20-DMA", "value": _pct(last_feat.get("breadth_pct_above_20dma"), 1),
         "threshold_good": 70, "threshold_bad": 30},
        {"id": "breadth_adv", "label": "% advancing today", "value": _pct(last_feat.get("breadth_pct_adv"), 1),
         "threshold_good": 65, "threshold_bad": 35},
        {"id": "breadth_thrust", "label": "50-DMA breadth 5d thrust", "value": _pct(last_feat.get("breadth_above_50_chg5"), 2),
         "threshold_good": 5, "threshold_bad": -5},
        {"id": "breadth_disp", "label": "21d cross-sectional dispersion", "value": _pct(last_feat.get("breadth_dispersion21"), 2),
         "threshold_good": None, "threshold_bad": None},
        {"id": "midcap_rs21", "label": "Midcap 21d relative strength", "value": _pct(last_feat.get("midcap_rs21"), 2),
         "threshold_good": 0, "threshold_bad": 0},
    ]
    # sector table
    sector_rows = []
    label_map = {"banknifty": "Bank Nifty", "niftyit": "Nifty IT", "auto": "Nifty Auto",
                 "fmcg": "Nifty FMCG", "pharma": "Nifty Pharma", "metal": "Nifty Metal",
                 "realty": "Nifty Realty", "energy": "Nifty Energy"}
    nret21 = close.pct_change(21).iloc[-1]
    nret63 = close.pct_change(63).iloc[-1]
    for name, df in sectors.items():
        sc = df["close"].dropna()
        if len(sc) < 2:
            continue
        sector_rows.append({
            "name": label_map.get(name, name),
            "last": _num(sc.iloc[-1], 1),
            "ret_1d_pct": _num((sc.iloc[-1] / sc.iloc[-2] - 1) * 100, 2),
            "ret_21d_pct": _num((sc.iloc[-1] / sc.iloc[-22] - 1) * 100, 2) if len(sc) > 21 else None,
            "ret_63d_pct": _num((sc.iloc[-1] / sc.iloc[-64] - 1) * 100, 2) if len(sc) > 63 else None,
            "rs_21d_pct": _num((sc.iloc[-1] / sc.iloc[-22] - 1 - nret21) * 100, 2) if len(sc) > 21 else None,
            "rs_63d_pct": _num((sc.iloc[-1] / sc.iloc[-64] - 1 - nret63) * 100, 2) if len(sc) > 63 else None,
        })
    sector_rows.sort(key=lambda x: (x["rs_21d_pct"] is None, -(x["rs_21d_pct"] or 0)))
    return {
        "breadth_cards": breadth_cards,
        "macro_cards": macro_cards,
        "sectors": sector_rows,
        "history": series,
        "snapshot": {
            "adv_dec_net": _pct(last_feat.get("breadth_net_adv_dec"), 1),
            "new_high_low_net": _pct(last_feat.get("breadth_new_high_low_net"), 1),
            "equal_weight_mom21": _pct(last_feat.get("breadth_eq_mom21"), 2),
            "fpi_net_21d": _num(last_feat.get("flow_fpi_net_21d"), 1),
            "dii_cash_net_1d": _num(last_feat.get("flow_dii_cash_net_1d"), 1),
            "fii_cash_net_1d": _num(last_feat.get("flow_fii_cash_net_1d"), 1),
        },
    }


def build_news_events_block(nifty, features=None):
    out = {"latest": [], "daily": [], "event_study": [], "event_counts": [],
           "summary": {}, "llm_daily": [], "factor_impact": [],
           "model_ablation": [], "prob_ablation": [], "short_term": [],
           "short_term_strategy": [], "strategy_summary": [],
           "score_quality": {}, "cutoff_audit": {}, "active_live": []}
    score_quality = {}
    if HEADLINES_PATH.exists():
        try:
            from nifty_improve.llm_sentiment import LLM_DAILY_PATH, merge_scores
            h = pd.read_csv(HEADLINES_PATH, parse_dates=["date"])
            h = h.sort_values("date", ascending=False)
            scored = merge_scores(h)
            if "llm_sent" not in scored.columns:
                scored["llm_sent"] = np.nan
                scored["llm_conf"] = np.nan
            latest = scored.head(120).copy()
            latest["events"] = latest["events"].fillna("").astype(str).map(
                lambda s: [e for e in s.split("|") if e])
            latest["link"] = latest["link"].fillna("")
            latest["source"] = latest["source"].fillna("")
            latest["date"] = latest["date"].dt.strftime("%Y-%m-%d")
            latest["llm_sent"] = pd.to_numeric(latest["llm_sent"], errors="coerce")
            latest["llm_conf"] = pd.to_numeric(latest["llm_conf"], errors="coerce")
            out["latest"] = [{
                "date": r["date"], "title": r["title"], "source": r["source"],
                "link": r["link"], "sent_norm": _num(r["sent_norm"], 4),
                "score": _num(r["score"], 3), "events": r["events"],
                "llm_sent": _num(r["llm_sent"], 3), "llm_conf": _num(r["llm_conf"], 3),
            } for _, r in latest.iterrows()]
            ev = h["events"].fillna("").astype(str)
            counts = ev.str.split("|").explode()
            counts = counts[counts != ""].value_counts().head(12)
            out["event_counts"] = [{"event": k.replace("ev_", ""), "count": int(v)} for k, v in counts.items()]
            last_day = h["date"].max()
            recent = scored[scored["date"] >= last_day - pd.Timedelta(days=3)]
            eval_sc = scored[scored["date"] >= pd.Timestamp("2018-01-01")]
            summary = {
                "total_headlines": int(len(h)),
                "latest_date": last_day.strftime("%Y-%m-%d"),
                "recent_count": int(len(recent)),
                "recent_mean_sentiment": _num(recent["sent_norm"].mean(), 3),
                "positive_share": _pct((h["sent_norm"] > 0).mean(), 1),
                "negative_share": _pct((h["sent_norm"] < 0).mean(), 1),
                "llm_scored": int(scored["llm_sent"].notna().sum()),
                "llm_recent_mean_sentiment": _num(recent["llm_sent"].dropna().mean(), 3)
                if recent["llm_sent"].notna().any() else None,
                "llm_recent_mean_conf": _num(recent["llm_conf"].dropna().mean(), 3)
                if recent["llm_conf"].notna().any() else None,
                "llm_recent_relevant_count": int((recent["llm_conf"].fillna(0) >= 0.25).sum()),
                "llm_recent_count": int(recent["llm_sent"].notna().sum()),
                "llm_relevant_share_pct": _pct((scored["llm_conf"].fillna(0) >= 0.25).mean(), 1),
                "llm_lexicon_corr_eval": _num(eval_sc["llm_sent"].corr(eval_sc["sent_norm"]), 3)
                if eval_sc["llm_sent"].notna().any() else None,
            }
            out["summary"] = summary
        except Exception as exc:
            print(f"  news block warning: {exc}")
    if NEWS_DAILY_PATH.exists():
        try:
            nd = pd.read_csv(NEWS_DAILY_PATH, index_col=0, parse_dates=True).tail(180)
            lmap = {}
            if (IMPROVED_DIR / "news_llm_daily.csv").exists():
                ld = pd.read_csv(IMPROVED_DIR / "news_llm_daily.csv", index_col=0, parse_dates=True)
                for dt, row in ld.iterrows():
                    lmap[pd.Timestamp(dt).normalize()] = row
            rows = []
            for dt, row in nd.iterrows():
                lr = lmap.get(pd.Timestamp(dt).normalize())
                rows.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "news_sent": _num(row["news_sent"], 3),
                    "news_sent_5d": _num(row["news_sent_5d"], 3),
                    "news_count": _num(row["news_count"], 1),
                    "llm_sent": _num(lr.get("llm_sent"), 3) if lr is not None else None,
                    "llm_sent_5d": _num(lr.get("llm_sent_5d"), 3) if lr is not None else None,
                    "llm_rel_count": _num(lr.get("llm_rel_count"), 1) if lr is not None else None,
                })
            out["daily"] = rows
            if lmap:
                lds = sorted(lmap.items())[-180:]
                out["llm_daily"] = [{
                    "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                    "llm_sent": _num(r.get("llm_sent"), 3),
                    "llm_sent_5d": _num(r.get("llm_sent_5d"), 3),
                    "llm_sent_21d": _num(r.get("llm_sent_21d"), 3),
                    "llm_conf": _num(r.get("llm_conf"), 3),
                    "llm_rel_count": _num(r.get("llm_rel_count"), 1),
                } for dt, r in lds]
        except Exception:
            pass
    ev_path = IMPROVED_DIR / "news_event_study.csv"
    if ev_path.exists():
        try:
            es = pd.read_csv(ev_path)
            out["event_study"] = _records(es)
        except Exception:
            pass
    # V4 news/LLM backtest outputs
    try:
        if (NEWS_LLM_DIR / "news_factor_impact.csv").exists():
            fi = pd.read_csv(NEWS_LLM_DIR / "news_factor_impact.csv")
            out["factor_impact"] = _records(fi[fi["period"] == "eval"].copy())
        if (NEWS_LLM_DIR / "news_model_ablation.csv").exists():
            ab = pd.read_csv(NEWS_LLM_DIR / "news_model_ablation.csv")
            keep = ["gated", "hedge_1m", "ens_resid", "ens_lex", "ens_llm",
                    "ens_llmrel", "ens_both", "resid_opt_lex_d0.5",
                    "resid_opt_llm_d0.5", "resid_opt_llmrel_d0.5"]
            ab = ab[(ab["period"] == "eval") & (ab["variant"].isin(keep))].copy()
            ab["raw_mape"] = np.nan
            out["model_ablation"] = _records(ab)
        if (NEWS_LLM_DIR / "news_prob_ablation.csv").exists():
            pb = pd.read_csv(NEWS_LLM_DIR / "news_prob_ablation.csv")
            out["prob_ablation"] = _records(pb[pb["period"] == "eval"].copy())
        if (NEWS_LLM_DIR / "news_short_term_backtest.csv").exists():
            out["short_term"] = _records(pd.read_csv(NEWS_LLM_DIR / "news_short_term_backtest.csv"))
        if (NEWS_LLM_DIR / "news_short_term_strategy.csv").exists():
            out["short_term_strategy"] = _records(pd.read_csv(NEWS_LLM_DIR / "news_short_term_strategy.csv"))
        if (NEWS_LLM_DIR / "news_strategy_summary.csv").exists():
            st = pd.read_csv(NEWS_LLM_DIR / "news_strategy_summary.csv")
            out["strategy_summary"] = _records(st[st["period"] == "eval"].copy())
        if (NEWS_LLM_DIR / "score_quality.json").exists():
            score_quality = json.loads((NEWS_LLM_DIR / "score_quality.json").read_text(encoding="utf-8"))
            out["score_quality"] = score_quality
        if (NEWS_LLM_DIR / "cutoff_audit.json").exists():
            out["cutoff_audit"] = json.loads((NEWS_LLM_DIR / "cutoff_audit.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"  news backtest block warning: {exc}")
    try:
        out["active_live"] = build_active_factor_block(features, _impact_lookup())
    except Exception as exc:
        print(f"  active factor block warning: {exc}")
    return out


def _strategy_stats(daily_ret: pd.Series, name: str):
    r = daily_ret.copy()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    vol = r.std() * np.sqrt(252)
    sharpe = r.mean() / (r.std() + 1e-12) * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    return {
        "strategy": name,
        "CAGR_pct": _num(cagr * 100, 2),
        "Vol_pct": _num(vol * 100, 2),
        "Sharpe": _num(sharpe, 2),
        "MaxDD_pct": _num(dd * 100, 2),
        "Active_pct": _num((r != 0).mean() * 100, 1),
    }


def build_strategy_evidence(nifty):
    close = nifty["close"]
    ret = close.pct_change().fillna(0.0)
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    vol63 = ret.rolling(63).std() * np.sqrt(252)
    mom252 = close / close.shift(252) - 1.0
    sig_trend = (close > sma200).shift(1).fillna(False).astype(float)
    sig_50_200 = ((close > sma200) & (sma50 > sma200)).shift(1).fillna(False).astype(float)
    sig_mom = (mom252 > 0).shift(1).fillna(False).astype(float)
    voltarget = np.minimum(1.0, 0.15 / vol63).shift(1).fillna(0.0)
    sig_vt = sig_trend * voltarget

    def with_cost(weight, cost=0.0005):
        turn = weight.diff().abs().fillna(weight.abs())
        return weight * ret - turn * cost

    out = []
    for period, start in [("2007–2026", None), ("2018–2026", "2018-01-01")]:
        rows = [
            _strategy_stats(ret if start is None else ret.loc[start:], "Buy & hold"),
            _strategy_stats(with_cost(sig_trend) if start is None else with_cost(sig_trend).loc[start:],
                            "SMA200 trend (long/flat, 5bp cost)"),
            _strategy_stats(with_cost(sig_50_200) if start is None else with_cost(sig_50_200).loc[start:],
                            "SMA50>200 trend (long/flat)"),
            _strategy_stats(with_cost(sig_mom) if start is None else with_cost(sig_mom).loc[start:],
                            "12-month momentum (long/flat)"),
            _strategy_stats(with_cost(sig_vt) if start is None else with_cost(sig_vt).loc[start:],
                            "SMA200 trend + 15% vol target"),
        ]
        for r in rows:
            r["period"] = period
        out.extend(rows)
    return out


def build_backtest_block(nifty):
    out = {}
    v2s = pd.read_csv(IMPROVED_DIR / "v2" / "v2_summary.csv")
    v2s = v2s.replace([np.inf, -np.inf], np.nan)
    out["summary"] = _records(v2s)
    for fname, key in [("v3_summary.csv", "v3_summary"), ("v3_prob_summary.csv", "v3_prob")]:
        p3 = IMPROVED_DIR / "v3" / fname
        if p3.exists():
            out[key] = _records(pd.read_csv(p3).replace([np.inf, -np.inf], np.nan))
    band = pd.read_csv(IMPROVED_DIR / "v2" / "v2_band_coverage.csv")
    out["band_coverage"] = _records(band)
    coefs_path = IMPROVED_DIR / "v2" / "v2_residual_coefficients.csv"
    if coefs_path.exists():
        c = pd.read_csv(coefs_path, index_col=0)
        c.index.name = "feature"
        c = c.reset_index()
        out["residual_coefficients"] = _records(c.head(35))
    ic_path = IMPROVED_DIR / "v2_feature_ic.csv"
    if ic_path.exists():
        ic = pd.read_csv(ic_path)
        ic = ic[(ic["period"] == "eval") & (ic["target"] == "r_actual")].copy()
        ic["abs_rank"] = ic["rank_ic"].abs()
        ic = ic.sort_values("abs_rank", ascending=False).head(30)
        out["feature_ic"] = _records(ic.drop(columns=["abs_rank"]))
    # cases
    cases = []
    for label, title, desc in [
        ("nov_2026", "November 2026 — regime-break failure", "Origin 30 Oct 2026 (bear regime); actual +13.4% rally missed by gated/hedge models."),
        ("dec_2026", "December 2026 — trend persistence", "Origin 30 Nov 2026 (bull regime); V2 residual model tracked Dec 1-18 within 0.6% MAPE."),
    ]:
        p = IMPROVED_DIR / "v2" / "cases" / f"{label}_v2_forecast.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["date"])
        actual = df["nifty_actual"].to_numpy(float)
        realized = np.isfinite(actual)
        series = []
        for i, row in df.iterrows():
            rec = {
                "date": row["date"].strftime("%Y-%m-%d"),
                "raw": _num(row.get("nifty_raw"), 1),
                "gated": _num(row.get("nifty_gated"), 1),
                "hedge": _num(row.get("nifty_hedge_1m"), 1),
                "resid_all_new": _num(row.get("nifty_resid_all_new"), 1),
                "actual": _num(row.get("nifty_actual"), 1),
                "band_p10": _num(row.get("hedge_cal_p10_regime"), 1),
                "band_p90": _num(row.get("hedge_cal_p90_regime"), 1),
            }
            series.append(rec)
        metrics_path = IMPROVED_DIR / "v2" / "cases" / "v2_case_summary.csv"
        metrics = []
        if metrics_path.exists():
            cm = pd.read_csv(metrics_path)
            cm = cm[cm["case"] == label]
            metrics = _records(cm)
        cases.append({
            "id": label, "title": title, "description": desc,
            "series": series, "metrics": metrics,
            "origin_date": metrics[0].get("origin_date") if metrics else None,
        })
    out["cases"] = cases
    out["strategies"] = build_strategy_evidence(nifty)
    ft = IMPROVED_DIR / "finetune_eval_summary.csv"
    if ft.exists():
        out["finetune"] = _records(pd.read_csv(ft))
    return out


def build_details():
    d = {}

    def add(key, title, definition, interpretation="", source="", how="", caveat=""):
        d[key] = {"title": title, "definition": definition, "interpretation": interpretation,
                  "source": source, "how": how, "caveat": caveat}

    add("forecast_engine", "Probabilistic forecast engine",
        "Terminal return distribution = 25% V2 model residual distribution around the central forecast path + 75% unconditional historical h-day Nifty return distribution (climatology). Bands grow with square-root of time.",
        "The conservative mixture avoids overconfident directional probabilities: the model has only mild edge over a random-walk climatology, so the distribution is deliberately anchored to long-run base rates.",
        "V2 walk-forward residuals + Nifty daily history 2007-2026",
        "For each simulation, r = r_center + z * vol21 * sqrt(h) for model draws; combined with empirical h-day returns. Quantiles and probabilities are weighted empirical quantiles of the mixture.",
        "Probabilities are unconditional-ish; regime breaks and extreme events can fall outside historical samples. This is a research tool, not investment advice.")
    add("prob_up", "Probability of positive return",
        "Weighted share of simulated terminal outcomes above the current Nifty close.",
        "Around 55-65% is normal for Nifty's long-term upward drift; values far from the base rate only matter if calibration shows skill.",
        "Probabilistic forecast engine")
    add("expected_range", "Expected 10-90% range",
        "The 10th to 90th percentile terminal prices from the mixture distribution, with expected absolute move and volatility.",
        "This is the planning range: 80% of simulated outcomes end inside it. Wider range = more uncertainty.",
        "Probabilistic forecast engine")
    add("scenario_base", "Scenario probabilities (Bear / Base / Bull)",
        "Bear = outcome worse than −threshold, Bull = better than +threshold, Base = between; threshold = 2% × sqrt(horizon/21).",
        "Scenario targets show the 10th, 50th and 90th percentile terminal prices.",
        "Probabilistic forecast engine")
    add("metric_median_mape", "Median path MAPE",
        "Median across forecasts of the mean absolute percentage error along the whole predicted path.",
        "Lower is better. A flat last-close forecast is a hard baseline (~1.86% at 1m in eval).",
        "Walk-forward evaluation 2018-2026")
    add("metric_direction", "End-direction accuracy",
        "Share of forecasts where predicted and actual end moves from the origin close have the same sign.",
        "~50% is coin flip; 58-67% is a modest directional edge before costs.",
        "Walk-forward evaluation 2018-2026")
    add("metric_hit2", "±2% endpoint hit rate",
        "Share of forecasts whose predicted end price is within ±2% of the actual end price.",
        "At 1 month the best model hits ~40%; use ranges rather than single points.",
        "Walk-forward evaluation 2018-2026")
    add("metric_beat_naive", "Beat-naive rate",
        "Share of origins where forecast path MAPE is lower than carrying the last observed close flat.",
        "A model with ~50% beat rate is at best comparable to a random walk.",
        "Walk-forward evaluation 2018-2026")
    add("metric_bias", "End bias",
        "Mean signed end error (predicted/actual − 1) × 100.",
        "Shows systematic over- or under-prediction. Near zero is desirable.",
        "Walk-forward evaluation 2018-2026")
    add("metric_brier", "Brier score (probability calibration)",
        "Mean squared error of predicted P(up) versus realized up/down outcomes.",
        "Lower is better; Brier skill score > 0 means beating the historical base-rate climatology. Values near zero mean probability forecasts are barely better than base rates.",
        "Walk-forward probabilistic evaluation")
    add("metric_pinball", "Pinball loss / CRPS proxy",
        "Mean quantile loss across the 10th, 25th, 50th, 75th, and 90th percentile forecasts.",
        "Measures calibration and sharpness of the whole distribution; compared with a random-walk climatology baseline.",
        "Walk-forward probabilistic evaluation")
    add("metric_coverage", "Interval coverage",
        "Share of realized outcomes falling inside the predicted 50% (25-75) or 80% (10-90) intervals.",
        "Calibrated 50% and 80% intervals should cover about 50% and 80% of outcomes.",
        "Walk-forward probabilistic evaluation")
    add("regime_trend", "Trend regime",
        "Bull if close > 200-DMA × 1.02; bear if close < 200-DMA × 0.98; else neutral.",
        "The raw model worked best in neutral/high-volatility regimes and failed in sustained low-vol bull trends.",
        "Daily Nifty prices", "", "Regimes are ex-ante but thresholds were chosen on historical data.")
    add("opt_pcr", "Put-call ratio (PCR)",
        "Total put open interest divided by total call open interest (nearest expiry, or all expiries).",
        "High PCR = put-heavy/fearful positioning; low PCR = call-heavy optimism. Often used as a contrarian positioning gauge.",
        "NSE F&O bhavcopy option chain")
    add("opt_atm_iv", "ATM implied volatility",
        "Average Black-Scholes implied volatility of at-the-money call and put for the nearest expiry.",
        "Market-implied expected move; high IV = stress and wider range; IV minus realized vol is the variance risk premium.",
        "NSE bhavcopy option prices")
    add("opt_iv_skew", "Implied volatility skew",
        "IV of ~3% OTM put minus IV of ~3% OTM call.",
        "Steep positive skew means downside protection is expensive (fear/hedging); negative skew means call demand/complacency.",
        "NSE bhavcopy option prices")
    add("opt_iv_term", "IV term structure",
        "ATM IV of the second expiry minus nearest expiry.",
        "Inverted/negative term structure signals near-term stress; upward-sloping term structure is normal calm conditions.",
        "NSE bhavcopy option prices")
    add("opt_max_pain", "Max pain",
        "Strike where total option-holder intrinsic payout is minimised (often acts as expiry magnet/hedging reference).",
        "Distance from spot shows whether the chain is pulling price up or down into expiry; not a strong directional forecast on its own.",
        "NSE bhavcopy option OI")
    add("opt_walls", "Call / put OI walls",
        "Strikes with the largest call and put open interest.",
        "Often referenced as potential resistance (call wall) and support (put wall) zones, especially near expiry.",
        "NSE bhavcopy option OI")
    add("fut_basis", "Futures basis",
        "Annualised premium/discount of the nearest Nifty futures over spot.",
        "Premium reflects carry/bullish positioning; discount reflects hedging pressure/stress.",
        "NSE bhavcopy index futures")
    add("participant_oi", "Participant-wise open interest",
        "NSE reports long and short index futures/options positions for FII, DII, proprietary traders and clients.",
        "Extreme FII net short futures positioning can precede short-covering rallies; extreme long positioning is crowded.",
        "NSE participant-wise OI files")
    add("breadth_above_50", "Breadth above 50-DMA",
        "Percentage of Nifty 50 constituents closing above their 50-day moving average.",
        "Broad participation supports healthy trends; narrow leadership warns of fragility.",
        "Nifty 50 constituent closes (Yahoo Finance; current membership proxy)")
    add("breadth_adv_dec", "Advance-decline breadth",
        "Share of Nifty 50 stocks advancing vs declining; net advance-decline line change.",
        "Confirms whether index moves are broad-based or driven by a few heavyweights.",
        "Nifty 50 constituent closes")
    add("fpi_flows", "Foreign portfolio investor flows",
        "Daily NSDL FPI equity net investment (INR crore), rolling 5d/21d sums and z-scores; lagged one trading day.",
        "Persistent foreign selling/buying can pressure markets; extremes are often contrarian at 1-3 months.",
        "NSDL daily FPI data via TIGZIG CSV")
    add("dii_flows", "DII cash flows",
        "NSE provisional domestic institutional investor cash-market net buying/selling (2026 history).",
        "Domestic institutions often absorb foreign selling; useful alongside FPI flows.",
        "NSE provisional data via ChartMine (2026 only)")
    add("news_sentiment", "News sentiment",
        "Finance-lexicon sentiment of Nifty/Sensex headlines from Google News RSS and direct market feeds; scored with negation/intensifier/India phrase rules.",
        "Extreme positive sentiment historically mean-reverts at 1-3 months; useful as risk/fade overlay, not standalone.",
        "20,205 headlines 2012-2026 + live RSS")
    return d


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def main():
    print("Loading data and building dashboard JSON...")
    bundle = load_market_bundle(extended=True)
    nifty = bundle["nifty"]
    macro_df = bundle["macro"].reindex(nifty.index).ffill()
    sectors = bundle["sectors"]
    last_date = nifty.index[-1]
    last_close = float(nifty["close"].iloc[-1])
    prev_close = float(nifty["close"].iloc[-2])

    # Extend derivative history for nicer option charts (last 60 sessions)
    try:
        from nifty_improve.derivatives import build_derivatives_features
        recent_dates = list(nifty.index[-60:])
        build_derivatives_features(recent_dates, nifty, refresh=False, max_workers=10)
        print("  recent derivatives history ready")
    except Exception as exc:
        print(f"  recent derivatives history skipped: {exc}")

    features = build_feature_frame(bundle)
    last_feat = features.iloc[-1]
    meta, _, _ = build_v2_meta()
    meta["end_date"] = pd.to_datetime(meta["end_date"])
    v2f = pd.read_csv(IMPROVED_DIR / "v2" / "v2_forecasts.csv")

    horizons, extra = build_forecast_block(nifty, features, meta, v2f, last_close)

    # market snapshot
    regime = "neutral" if abs(last_feat["trend_dist"]) <= 0.02 else (
        "bull" if last_feat["trend_dist"] > 0 else "bear")
    sma200 = float(last_feat.get("sma200", np.nan))
    market = {
        "origin_date": last_date.strftime("%Y-%m-%d"),
        "last_close": last_close,
        "prev_close": prev_close,
        "change_pts": _num(last_close - prev_close, 2),
        "change_pct": _num((last_close / prev_close - 1) * 100, 2),
        "regime": regime,
        "trend_dist_pct": _pct(last_feat.get("trend_dist"), 2),
        "sma200": _num(sma200, 1),
        "rsi14": _num(50 + 50 * float(last_feat.get("rsi_c", 0.0)), 1),
        "atr_pct": _pct(last_feat.get("atr_pct"), 2),
        "realized_vol_21_ann_pct": _pct(float(last_feat.get("vol21", 0.0)) * np.sqrt(252), 2),
        "vol_ratio": _num(last_feat.get("vol_ratio"), 2),
        "vix": _num(last_feat.get("vix"), 2),
        "vix_pct": _pct(last_feat.get("vix_pct"), 1),
        "momentum_63d_z": _num(last_feat.get("mom63_z"), 2),
        "golden_cross_pct": _pct(last_feat.get("golden"), 2),
        "gainers_breadth_pct": _pct(last_feat.get("breadth_pct_adv"), 1),
    }

    # price history last 260 days
    hist_idx = nifty.index[-260:]
    price_history = [{
        "date": dt.strftime("%Y-%m-%d"),
        "close": _num(nifty.loc[dt, "close"], 1),
        "sma50": _num(nifty["close"].rolling(50).mean().loc[dt], 1) if dt in nifty.index[nifty.index >= nifty.index[49]] else None,
        "sma200": _num(nifty["close"].rolling(200).mean().loc[dt], 1) if dt in nifty.index[nifty.index >= nifty.index[199]] else None,
    } for dt in hist_idx]

    signals = build_signals(nifty, features, meta, last_feat)
    options = build_options_block(nifty, features)
    breadth_macro = build_breadth_macro_block(nifty, features, macro_df, sectors)
    news = build_news_events_block(nifty, features)
    try:
        constituents = build_live_constituent_block(last_date)
    except Exception as exc:
        print(f"  constituents block skipped: {exc}")
        constituents = None
    backtest = build_backtest_block(nifty)
    calibration = {
        "hedge_1m": evaluate_probabilistic(meta, v2f, "hedge_1m", 21),
        "ens_resid_63": evaluate_probabilistic(meta, v2f, "ens_resid", 63),
    }
    backtest["calibration"] = calibration

    # derivatives history (recent + sparse origins)
    deriv_hist = []
    try:
        dfeat = pd.read_csv(IMPROVED_DIR / "derivatives_features.csv", index_col=0, parse_dates=True)
        dfeat = dfeat.loc[dfeat.index >= (last_date - pd.Timedelta(days=180))]
        dfeat = dfeat.sort_index()
        for dt, r in dfeat.iterrows():
            deriv_hist.append({
                "date": dt.strftime("%Y-%m-%d"),
                "pcr": _num(r.get("opt_pcr_oi_near"), 3),
                "atm_iv": _pct(r.get("opt_atm_iv"), 2),
                "iv_skew": _pct(r.get("opt_iv_skew"), 2),
                "iv_term": _pct(r.get("opt_iv_term"), 2),
                "basis": _pct(r.get("fut_basis_ann"), 2),
            })
    except Exception:
        pass
    options["history"] = deriv_hist

    details = build_details()
    details["news_llm"] = {
        "title": "LLM news sentiment (OpenCode Go)",
        "definition": "Point-in-time sentiment scoring of Nifty/Sensex headlines by Claude Haiku 5.5 via OpenCode Go. Each headline gets a score in [-1, 1] for expected 1-5 day Indian equity impact and a confidence/relevance score 0-1, judged only from the headline text with no future information in the prompt.",
        "interpretation": "In the 2018-2026 walk-forward test LLM sentiment had a modest contrarian signal at 21-63 days (similar to the lexicon but cleaner and with relevance confidence); 1-day/5-day causal ridge models did not beat a naive forecast, and adding news to the V2 residual stack did not reliably improve the headline model. Treat news as a fade/attention overlay, not a standalone alpha source.",
        "source": "OpenCode Go LLM (claude-haiku-5-5) scoring of 20,526 Google News RSS / direct RSS headlines; strict retroactive cutoff (daily features lagged one trading day)",
        "how": "Daily headline mean, confidence-weighted mean, rolling 3/5/21-day averages, relevant-headline count (confidence >= 0.25), positive/negative ratios and confidence. Model/impact evaluation uses walk-forward origins and causal rolling-tercile contrarian strategies (5bp cost per position change).",
        "caveat": "LLM scoring retains model priors and may contain parametric knowledge of historical events; prompts hide dates and outcomes and only include the headline text. The 21-day contrarian strategy t-stat is about 1.0 (weak evidence), and overlapping daily return ICs overstate effective sample size.",
    }
    details["active_factors"] = {
        "title": "Active factor monitor",
        "definition": "Live readings of the daily-changing market factors (news, volatility, options positioning, FII/DII flows, breadth, global rates/risk, ETFs, stock F&O) with their historical 2018-2026 rank information coefficient at 1D/5D/21D/63D horizons.",
        "interpretation": "Short horizons (1D/5D) are dominated by fast risk/positioning moves (e.g., US 5Y yield change, Asia returns, DII flows), while 21D/63D show stronger mean-reversion/contrarian effects from trailing returns, concentration and news sentiment. Rank IC is descriptive, not a guarantee.",
        "source": "Nifty/Sector/Macro daily data, NSE F&O bhavcopy, participant OI, NSDL FPI / provisional FII-DII flows, ETFs, global cross-asset, constituent breadth and LLM news features",
        "how": "Rank IC = Spearman correlation between feature at close t (news lagged one trading day) and forward Nifty log return over h sessions, evaluation 2018-2026. High-minus-low tercile spread is the mean forward return difference between top and bottom thirds of the feature.",
        "caveat": "Overlapping horizons (21D/63D) reduce independent observations; relationships vary by regime and feature definitions change over time. Monitor is for context, not a mechanical trading rule.",
    }
    details["stock_aggregation"] = {
        "title": "Stock-level Kronos aggregation",
        "definition": "Each Nifty 50 constituent is forecast individually with batched Kronos-base (256-bar context), then combined using point-in-time index membership and free-float weights to produce aggregate predicted return, breadth, dispersion, sector contributions and a covariance-aware range.",
        "interpretation": "A cross-check and attribution layer for the index forecast: broad participation (high predicted breadth) supports the index path; narrow heavyweights-driven predictions are more fragile. It is not a deterministic index target.",
        "source": "Nifty 50 constituent OHLCV (Yahoo Finance), NSE Indices constituent list, index replacement history, batched Kronos-base forecasts",
        "how": "Stock predicted return = log(predicted end close / origin close). Weighted return = sum(weight_i x predicted return_i). Equal-weight return = simple mean. Contribution = weight_i x predicted return_i. Free-float weights approximate official Nifty weights using latest float shares x historical prices; membership is rebuilt at each origin from the index replacement table.",
        "caveat": "Share counts are a latest snapshot (historical shares outstanding vary), and stock forecasts are single-sample batched paths carrying high idiosyncratic error. History panel: top-15 free-float names (11-15 active per origin, ~55% dev / ~69% eval index weight). Raw Kronos paths have a persistent bearish bias and are not used as the headline index target; the live page forecasts all 50 constituents for attribution.",
    }
    # Add signal details
    for sig in signals:
        d = details[f"signal_{sig['id']}"] = {
            "title": sig["name"],
            "definition": sig["description"],
            "interpretation": sig["how_to_use"],
            "source": sig["source"],
            "how": "Conditional historical forward-return statistics grouped by signal state. Sample sizes and quantiles shown per horizon in the signal detail panel.",
            "caveat": "Descriptive conditional statistics; not proof of causality. Multiple testing and small samples mean edges can be regime-specific or noise.",
        }

    data_sources = [
        {"name": "Nifty 50 daily OHLCV", "vendor": "Yahoo Finance (^NSEI)", "cadence": "Daily", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "2007-09-17 to present; volume repaired for 2007-2012 via ETF + heavyweight proxy", "used_for": "Price history, trend/vol/momentum features, Kronos forecasting"},
        {"name": "Sector indices", "vendor": "Yahoo Finance (^NSEBANK, ^CNXIT, ^CNXAUTO, ^CNXFMCG, ^CNXPHARMA, ^CNXMETAL, ^CNXREALTY, ^CNXENERGY)", "cadence": "Daily", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "2007/2010-2011 onward (Nifty IT/Bank from 2007)", "used_for": "Sector context, relative strength and residual models"},
        {"name": "NSE F&O bhavcopy", "vendor": "NSE archives (old + UDiFF formats)", "cadence": "Daily EOD", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "2018-2026 origin dates + recent 60 sessions", "used_for": "Option PCR, ATM IV, IV skew/term structure, max pain, OI walls, futures basis/OI"},
        {"name": "Participant-wise open interest", "vendor": "NSE archives", "cadence": "Daily EOD", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "2014+ with gaps; 100% of 2018-2026 eval origins", "used_for": "FII/DII/Pro/Client index futures and options positioning"},
        {"name": "FPI / FII-DII cash flows", "vendor": "NSDL via TIGZIG CSV; provisional NSE FII/DII via ChartMine (2026)", "cadence": "Daily (lagged 1 trading day)", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "FPI 2004-2026; DII cash 2026 only", "used_for": "Flow z-scores and residual models"},
        {"name": "Market breadth", "vendor": "Yahoo Finance (Nifty 50 constituents + Midcap 50)", "cadence": "Daily", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "Legacy breadth 49 names 2007-2026 (current-membership proxy); V3 constituent breadth uses point-in-time membership from replacement history", "used_for": "Advance-decline, % above MAs, breadth thrust, dispersion, midcap RS, equal-vs-cap weight momentum"},
        {"name": "Nifty 50 constituents (point-in-time)", "vendor": "NSE Indices constituent CSV; Wikipedia NIFTY 50 replacement table; Yahoo Finance adjusted OHLCV & free-float shares", "cadence": "Daily; universe refreshed on demand", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "91 symbols with OHLCV (2007-2026); exact 50-name membership rebuilt for every origin from 64 index replacements; latest free-float share snapshot", "used_for": "Stock-level Kronos forecasts, weighted aggregation, covariance/risk, constituent breadth"},
        {"name": "Stock-level Kronos forecasts", "vendor": "Batched Kronos-base on 50 Nifty constituents (RTX GPU)", "cadence": "On refresh (~1 min live) / walk-forward cache", "latest": (constituents or {}).get("origin_date", last_date.strftime("%Y-%m-%d")),
         "coverage": "Top-15 free-float names (~66% weight) at all 223 walk-forward origin-horizons + Nov/Dec cases; all 50 live constituents for 21d/63d", "used_for": "Aggregate predicted return, predicted breadth, dispersion, sector contribution, covariance-aware error"},
        {"name": "Phase-3 orthogonal data", "vendor": "Yahoo Finance (US VIX/VVIX, US 5Y/30Y/3M yields, INDA/EEM, copper, Brent, Asia indices, Nifty 500, NIFTYBEES/BANKBEES/ITBEES); NSE full F&O bhavcopy (stock futures/options); option surface enhancements; news uncertainty", "cadence": "Daily EOD; US series lagged 1 trading day", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "Global yields/VIX/EEM/Asia 2007+; INDA 2012+; NIFTYBEES 2009+ (ITBEES 2020+); Nifty 500 2007+; stock F&O 152 origin dates + recent; option gamma/skew 208 cached sessions", "used_for": "Global rates/risk, ETF flow proxies, stock futures OI/basis breadth, option gamma/skew/tails, news uncertainty, constituent breadth"},
        {"name": "Macro / global", "vendor": "Yahoo Finance (India VIX, S&P 500, Nasdaq, USD/INR, crude, gold, US 10Y, DXY)", "cadence": "Daily; US series lagged 1 trading day", "latest": last_date.strftime("%Y-%m-%d"),
         "coverage": "2007-2026", "used_for": "Macro features and risk regime context"},
        {"name": "News", "vendor": "Google News RSS + Economic Times, Moneycontrol, Business Standard, LiveMint, BusinessLine RSS", "cadence": "Live fetch; historical monthly archive", "latest": news.get("summary", {}).get("latest_date", last_date.strftime("%Y-%m-%d")),
         "coverage": "20,526 lexicon-scored headlines 2012-2026 + live; all 20,526 also LLM-scored", "used_for": "Lexicon sentiment, attention, event tags and news backtests"},
        {"name": "LLM news sentiment", "vendor": "OpenCode Go (claude-haiku-5-5) via local OpenCode service / OPENCODE_GO_API_KEY", "cadence": "Incremental live scoring + full archive cache", "latest": news.get("summary", {}).get("latest_date", last_date.strftime("%Y-%m-%d")),
         "coverage": "20,526 headlines scored point-in-time (title only, no date/outcome in prompt); daily features lagged one trading day", "used_for": "Live LLM sentiment, news relevance/confidence, experimental 21D contrarian overlay, news backtest comparison"},
    ]

    methodology = {
        "title": "Methodology, validation and limitations",
        "summary": (
            "This dashboard combines a Kronos-based central forecast path with V2 adaptive experts, options/F&O positioning, "
            "breadth, macro and news features, V3 research on stock-level constituent aggregation and orthogonal data, and V4 "
            "LLM-scored news sentiment. Forecasts are intentionally presented as probability distributions and ranges, not deterministic point predictions."
        ),
        "sections": [
            {"heading": "Central forecast",
             "body": "1-month central path: adaptive online hedge over raw Kronos, regime-gated 10/90 drift overlay, trailing drift and flat, weighted by inverse recent realized MAPE over the last 20 ended same-horizon forecasts. Neutral regimes use the raw Kronos path. 3-month central path: causal residual ensemble on top of the gated path using technical, macro, breadth, options and participant positioning features."},
            {"heading": "Probability distribution",
             "body": "Terminal distribution is a conservative mixture: 25% V2 model residual distribution around the central path plus 75% unconditional historical h-day return distribution. Standardized residuals are scaled by current 21-day realized volatility and square-root of horizon. Quantile paths interpolate end offsets with square-root time scaling."},
            {"heading": "Stock-level aggregation & Phase-3 data (V3)",
             "body": "Point-in-time Nifty 50 membership is rebuilt for every origin from the index replacement table; top-15 free-float weighted constituents (11-15 active names, ~55% dev / ~69% eval index weight) are forecast with batched Kronos and aggregated into weighted/equal-weight predicted return, breadth, dispersion, sector contributions and covariance-aware error. Phase-3 additions: global rates/risk (US VIX/VVIX, US 5Y/30Y/3M yields, INDA/EEM, Asia, copper/gold, Brent), Nifty 500, ETF turnover/flow proxies, stock futures/options OI and basis breadth, option gamma/skew/tails, news uncertainty and point-in-time constituent breadth. All are causal (US closes lagged one trading day; residual models train only on ended forecasts)."},
            {"heading": "Validation protocol",
             "body": "Walk-forward evaluation on 2018-2026 origins (73 one-month, 36 three-month forecasts) with all losses trained only on forecasts whose end_date <= origin_date. V3 re-tests all 223 origins on the same protocol, including causal BMA expert weights based only on prior ended-forecast MAPE. Foreign flow series lagged one trading day; EOD option bhavcopy/participant OI used for the next session. Metrics: median path MAPE, direction, ±2% hit, beat-naive, Brier score, pinball loss, interval coverage and calibration bins."},
            {"heading": "What the evidence shows",
             "body": "The models have only modest directional edge over flat/drift baselines. 3m V2 models improve median MAPE from 3.42% (gated) to 2.84% (residual ensemble) and direction to 61-64%, with options/breadth features carrying most incremental signal. 1m adaptive hedge improves median MAPE modestly from 1.88% to 1.80% with ±2% hit ~40%. V3 stock aggregation and Phase-3 data did not reliably beat these: best new 1m stock variant was 1.82% median MAPE (higher direction 63.0% and ±2% hit 42.5%), best new 3m stock variant 2.91% (higher ±2% hit 19.4%), and Brier differences were within noise (1m 0.236 vs 0.239; 3m 0.217 vs 0.218 on n=32). The causal BMA blend was worse (1.98% / 3.02%). Therefore the V2 central model and 25/75 probability mixture remain the live headline forecast; V3 data are retained for attribution and shown openly in the backtest table and the Constituents & stocks page. Probabilistic skill vs climatology remains near zero — do not treat probabilities as strong alpha."},
            {"heading": "News & LLM sentiment (V4 backtest)",
             "body": "All 20,526 headlines were scored point-in-time by Claude Haiku 5.5 via OpenCode Go (score -1..+1 for 1-5 day Indian equity impact + confidence; title only, no date/outcome in prompt). LLM vs lexicon agreement is 0.64; LLM flags 40% of headlines as relevant (confidence >= 0.25) versus lexicon scoring everything. Strict retroactive cutoff (daily features lagged one trading day) 2018-2026 eval: LLM sentiment has a modest contrarian signal that grows with horizon — 21D rank IC -0.076 vs lexicon -0.048; 63D -0.092 vs -0.090; 5D -0.070 (attention/relevant count) vs -0.062; 1D near zero. A causal rolling-tercile contrarian strategy on LLM 21D sentiment produced +45.9% net cumulative return at 21D (Sharpe 0.35, t≈1.0) vs -23.6% (Sharpe -0.12) for lexicon; evidence is weak and gross of larger real-world frictions. Adding lexicon/LLM blocks to the V2 residual stack did not reliably beat V2 (3M ens_lex 2.71% median MAPE but direction fell to 50%; ens_llm 3.04%; 1M all news ensembles >2.1% vs V2 hedge 1.80%), and causal 1D/5D daily ridge models did not beat a naive forecast. Decision: V2 headline forecast unchanged; LLM sentiment is implemented in the live dashboard (headlines, sentiment trend, signal, horizon impact table, active-factor monitor) and as an experimental contrarian overlay, not as a headline model input."},
            {"heading": "Known failure modes",
             "body": "Regime breaks and sharp reversals (e.g., November 2026 +13.4% rally after a bear regime) are not caught by backward-looking weights or stationary historical residuals; bands can fail badly. Raw Kronos paths have a persistent bearish bias (raw 1m end bias -3.6% in eval), which also appears in raw stock-level forecasts; the V2 overlay/hedge adjusts for it but raw constituent aggregate returns should not be read as index targets. Overlapping walk-forward windows inflate apparent sample size; 3m evaluation has only 36 origins. LLM scores may carry model priors about historical events even though dates/outcomes are hidden; news strategy t-stats are weak. No transaction costs, slippage or position sizing are modeled."},
            {"heading": "Data timing & caveats",
             "body": "Option-chain/participant OI and stock F&O bhavcopy are end-of-day data used for the next session; FPI flows and news (lexicon and LLM) are lagged one day; US/global instruments are lagged one trading day. Breadth uses point-in-time membership for constituent breadth and a legacy current-membership proxy for the original 49-stock breadth block. Participant OI coverage is incomplete in early development years; DII cash-flow history is only 2026. Free-float weights use latest float-share counts x historical prices (approximation to official Nifty weights); India 10-year G-sec daily history was not available from a free reliable endpoint, so global yield-curve factors are used instead. All outputs are research, not investment advice."},
        ],
    }

    dashboard = {
        "meta": {
            "title": "Kronos Nifty Intelligence",
            "subtitle": "Probabilistic Nifty 50 outlook, positioning & evidence",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "origin_date": last_date.strftime("%Y-%m-%d"),
            "last_updated": last_date.strftime("%Y-%m-%d"),
            "disclaimer": "Research and educational tool. Not investment advice. Forecasts are probabilistic and can fail in regime breaks.",
            "model_weight": MODEL_WEIGHT,
        },
        "market": market,
        "horizons": horizons,
        "price_history": price_history,
        "signals": signals,
        "options": options,
        "breadth_macro": breadth_macro,
        "news": news,
        "constituents": constituents,
        "backtest": backtest,
        "details": details,
        "data_sources": data_sources,
        "methodology": methodology,
    }
    DATA_PATH.write_text(json.dumps(_clean_json(dashboard), separators=(",", ":")), encoding="utf-8")
    size_kb = DATA_PATH.stat().st_size / 1024
    print(f"Saved {DATA_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
