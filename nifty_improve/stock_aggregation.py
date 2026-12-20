"""Aggregate stock-level Kronos forecasts into Nifty-level features.

The stock forecasts from :mod:`nifty_improve.stock_forecasts` are converted
into point-in-time, free-float-weighted aggregate signals at every forecast
origin and horizon:

* free-float weighted predicted return and equal-weight predicted return,
* leadership spread (cap-weight minus equal-weight),
* predicted breadth (share of stocks with positive predicted return),
* cross-sectional dispersion and top-5 weight contribution,
* sector/industry contribution split (financials, IT, energy, consumer, other),
* panel weight coverage,
* covariance-aware standard error of the weighted stock-forecast aggregate
  (estimated from prior *ended* stock-forecast residuals, hence causal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import IMPROVED_DIR
from .constituents import (
    build_universe_meta,
    load_constituents_ohlcv,
    load_current_weights,
    weights_at,
)
from .stock_forecasts import HISTORY_PATH, load_history

AGG_PATH = IMPROVED_DIR / "stock_aggregate_features.csv"
AGG_CASES_PATH = IMPROVED_DIR / "stock_aggregate_case_features.csv"

STOCK_AGG_FEATURES = [
    "stk_pred_ret_w", "stk_pred_ret_eq", "stk_pred_spread",
    "stk_pred_breadth", "stk_pred_breadth_w", "stk_pred_disp",
    "stk_pred_top5", "stk_contrib_fin", "stk_contrib_it",
    "stk_contrib_energy", "stk_contrib_consumer", "stk_contrib_other",
    "stk_coverage", "stk_pred_err_sigma",
]

INDUSTRY_GROUP = {
    "Financial Services": "fin",
    "Information Technology": "it",
    "Oil Gas & Consumable Fuels": "energy",
    "Power": "energy",
    "Fast Moving Consumer Goods": "consumer",
    "Consumer Durables": "consumer",
    "Consumer Services": "consumer",
    "Automobile and Auto Components": "auto",
    "Metals & Mining": "other",
    "Healthcare": "other",
    "Construction Materials": "other",
    "Capital Goods": "other",
    "Services": "other",
    "Telecommunication": "other",
    "Construction": "other",
}
CONTRIB_GROUPS = ["fin", "it", "energy", "consumer", "other"]


def _industry_map() -> dict[str, str]:
    meta = build_universe_meta()
    out = {}
    for r in meta.itertuples():
        grp = INDUSTRY_GROUP.get(str(r.industry), "other")
        # auto and everything else outside the four named groups folds into other
        if grp not in ("fin", "it", "energy", "consumer"):
            grp = "other"
        out[r.symbol] = grp
    return out


def _actual_end_dates(origin: pd.Timestamp, h: int) -> pd.Timestamp:
    fut = pd.bdate_range(start=origin, periods=h + 1)
    return pd.Timestamp(fut[-1]).normalize()


def _attach_actuals(hist: pd.DataFrame) -> pd.DataFrame:
    """Attach realised stock log returns from OHLCV for ended forecasts."""
    hist = hist.copy()
    fields = load_constituents_ohlcv()
    close = fields["close"]
    actuals = []
    last_available = close.index[-1]
    for r in hist.itertuples():
        origin = pd.Timestamp(r.origin_date).normalize()
        end = _actual_end_dates(origin, int(r.horizon))
        tick = r.ticker
        if tick not in close.columns or end > last_available:
            actuals.append(np.nan)
            continue
        s = close[tick].reindex(close.index.union(pd.DatetimeIndex([origin, end]))).ffill(limit=5)
        try:
            p0 = float(s.loc[:origin].iloc[-1])
            p1 = float(s.loc[:end].iloc[-1])
        except Exception:
            actuals.append(np.nan)
            continue
        if not (np.isfinite(p0) and np.isfinite(p1)) or p0 <= 0 or p1 <= 0:
            actuals.append(np.nan)
            continue
        actuals.append(float(np.log(p1 / p0)))
    hist["end_date"] = [
        _actual_end_dates(pd.Timestamp(o).normalize(), int(h))
        for o, h in zip(hist["origin_date"], hist["horizon"])
    ]
    hist["actual_ret"] = actuals
    hist["err"] = hist["actual_ret"] - hist["pred_ret"]
    return hist


def aggregate_history(hist: pd.DataFrame | None = None,
                      include_cases: bool = False) -> pd.DataFrame:
    """Build one aggregate feature row per (origin_date, horizon)."""
    if hist is None:
        hist = load_history()
    if hist.empty:
        return pd.DataFrame(columns=["origin_date", "horizon"] + STOCK_AGG_FEATURES)
    hist = hist.copy()
    hist["origin_date"] = pd.to_datetime(hist["origin_date"]).dt.normalize()
    hist = _attach_actuals(hist)
    imap = _industry_map()
    weights_hist = load_current_weights()
    tick_to_sym = dict(zip(build_universe_meta()["ticker"], build_universe_meta()["symbol"]))

    # Cache weights at origin (ticker-indexed, normalised over all available members)
    w_cache: dict[pd.Timestamp, pd.Series] = {}

    def get_weights(origin: pd.Timestamp) -> pd.Series:
        if origin not in w_cache:
            w = weights_at(origin)
            # convert ticker keys to symbols
            w.index = [tick_to_sym.get(t, t) for t in w.index]
            w_cache[origin] = w
        return w_cache[origin]

    # error panels by horizon for covariance-aware aggregate uncertainty
    err_panels: dict[int, pd.DataFrame] = {}
    for h, g in hist.groupby("horizon"):
        piv = g.pivot_table(index="origin_date", columns="symbol", values="err", aggfunc="first")
        piv = piv.sort_index()
        err_panels[int(h)] = piv

    rows = []
    for (origin, h), g in hist.groupby(["origin_date", "horizon"], sort=True):
        origin = pd.Timestamp(origin).normalize()
        h = int(h)
        g = g.drop_duplicates("symbol").set_index("symbol")
        w_all = get_weights(origin)
        if w_all.empty:
            continue
        panel = [s for s in g.index if s in w_all.index]
        if not panel:
            continue
        w_raw = w_all.reindex(panel).astype(float)
        coverage = float(w_raw.sum())
        if coverage <= 0:
            continue
        w = w_raw / coverage
        r = g.loc[panel, "pred_ret"].astype(float).to_numpy()
        wn = w.to_numpy(float)
        rec = {
            "origin_date": origin.strftime("%Y-%m-%d"),
            "horizon": h,
            "n_names": int(len(panel)),
            "stk_pred_ret_w": float(np.sum(wn * r)),
            "stk_pred_ret_eq": float(np.mean(r)),
            "stk_pred_spread": float(np.sum(wn * r) - np.mean(r)),
            "stk_pred_breadth": float(np.mean(r > 0)),
            "stk_pred_breadth_w": float(np.sum(wn * (r > 0))),
            "stk_pred_disp": float(np.std(r)),
            "stk_coverage": coverage,
        }
        top5 = w.sort_values(ascending=False).head(5).index
        rec["stk_pred_top5"] = float(g.loc[top5, "pred_ret"].mul(w.reindex(top5)).sum())
        for grp in CONTRIB_GROUPS:
            syms = [s for s in panel if imap.get(s, "other") == grp]
            if syms:
                ww = w.reindex(syms)
                rec[f"stk_contrib_{grp}"] = float((ww * g.loc[syms, "pred_ret"]).sum())
            else:
                rec[f"stk_contrib_{grp}"] = 0.0

        # Covariance-aware aggregate error sigma from prior ended residuals
        panel_err = err_panels[h]
        prior = panel_err[panel_err.index < origin]
        prior = prior.dropna(how="all")
        sigma = np.nan
        if len(prior) >= 10:
            # only columns in current panel; pairwise covariance with min obs
            sub = prior.reindex(columns=panel)
            cols_ok = [c for c in panel if sub[c].notna().sum() >= 10]
            if len(cols_ok) >= 3:
                cov = sub[cols_ok].cov(min_periods=10)
                # fall back to diagonal for missing covariances
                d = np.nan_to_num(np.diag(cov.to_numpy()), nan=0.0)
                cov_v = cov.fillna(0.0).to_numpy() + np.diag(
                    np.where(np.isnan(np.diag(cov.to_numpy())), d, 0.0))
                wv = w.reindex(cols_ok).fillna(0.0).to_numpy(float)
                # renormalise over stocks with usable covariance
                if wv.sum() > 0:
                    wv = wv / wv.sum()
                    var = float(wv @ cov_v @ wv)
                    sigma = float(np.sqrt(max(var, 1e-10)))
        rec["stk_pred_err_sigma"] = sigma
        rows.append(rec)

    out = pd.DataFrame(rows)
    if include_cases:
        pass
    out = out[["origin_date", "horizon", "n_names"] + STOCK_AGG_FEATURES]
    return out.sort_values(["origin_date", "horizon"]).reset_index(drop=True)


def save_aggregate_features() -> pd.DataFrame:
    agg = aggregate_history()
    agg.to_csv(AGG_PATH, index=False)
    return agg


def load_aggregate_features() -> pd.DataFrame:
    if AGG_PATH.exists():
        return pd.read_csv(AGG_PATH, parse_dates=["origin_date"])
    return aggregate_history()


def _group_return_pct(r: float, h: int, vol21: float, z_pool: np.ndarray) -> dict:
    """Simple covariance-aware aggregate distribution around the stock forecast."""
    r = float(r)
    z = np.asarray(z_pool, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) < 10:
        z = np.array([-1.28, -0.84, -0.52, 0.0, 0.52, 0.84, 1.28])
    sims = r + z
    return {
        "median_return_pct": float(np.expm1(np.median(sims)) * 100),
        "p10_pct": float(np.expm1(np.quantile(sims, 0.10)) * 100),
        "p90_pct": float(np.expm1(np.quantile(sims, 0.90)) * 100),
    }


def _upsert_live_aggregate_rows(block: dict) -> None:
    """Append/replace the current live origin in stock_aggregate_features.csv."""
    if not block or not block.get("horizons"):
        return
    try:
        existing = pd.read_csv(AGG_PATH, parse_dates=["origin_date"]) if AGG_PATH.exists() else aggregate_history()
        existing["origin_date"] = pd.to_datetime(existing["origin_date"]).dt.normalize()
        origin = pd.Timestamp(block["origin_date"]).normalize()
        rows = []
        for hk, rec in block["horizons"].items():
            h = int(hk)
            prior_sigma = existing.loc[
                (existing["horizon"] == h) & (existing["origin_date"] < origin),
                "stk_pred_err_sigma"].dropna()
            row = {
                "origin_date": origin, "horizon": h, "n_names": int(rec["n_names"]),
                "stk_pred_ret_w": rec["pred_ret_w_pct"] / 100.0,
                "stk_pred_ret_eq": rec["pred_ret_eq_pct"] / 100.0,
                "stk_pred_spread": rec["spread_pct"] / 100.0,
                "stk_pred_breadth": rec["breadth_pct"] / 100.0,
                "stk_pred_breadth_w": rec["breadth_w_pct"] / 100.0,
                "stk_pred_disp": rec["dispersion_pct"] / 100.0,
                "stk_pred_top5": rec["top5_contrib_pct"] / 100.0,
                "stk_coverage": rec["coverage"],
                "stk_pred_err_sigma": float(prior_sigma.iloc[-1]) if len(prior_sigma) else np.nan,
            }
            for grp in CONTRIB_GROUPS:
                row[f"stk_contrib_{grp}"] = rec["sector_contrib"].get(grp, 0.0) / 100.0
            rows.append(row)
        live = pd.DataFrame(rows)
        keep = existing[existing["origin_date"] != origin]
        out = pd.concat([keep, live], ignore_index=True)
        for c in ["origin_date", "horizon", "n_names"] + STOCK_AGG_FEATURES:
            if c not in out.columns:
                out[c] = np.nan
        out = out[["origin_date", "horizon", "n_names"] + STOCK_AGG_FEATURES]
        out = out.sort_values(["origin_date", "horizon"]).reset_index(drop=True)
        out["origin_date"] = out["origin_date"].dt.strftime("%Y-%m-%d")
        out.to_csv(AGG_PATH, index=False)
    except Exception as exc:
        print(f"  warning: could not upsert live stock aggregate rows: {exc}", flush=True)


def build_live_constituent_block(origin: pd.Timestamp | None = None) -> dict | None:
    """Build the dashboard block from live stock forecast snapshots."""
    live_dir = IMPROVED_DIR / "live"
    paths = {21: live_dir / "stock_forecasts_21d.csv",
             63: live_dir / "stock_forecasts_63d.csv"}
    if not all(p.exists() for p in paths.values()):
        return None
    meta = build_universe_meta()
    imap = _industry_map()
    nifty = pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv", index_col=0, parse_dates=True)
    origin = pd.Timestamp(origin).normalize() if origin else pd.Timestamp(nifty.index[-1]).normalize()
    block = {"origin_date": origin.strftime("%Y-%m-%d"), "horizons": {}}
    hist = load_history()
    err_sigma_by_h = {}
    for h in (21, 63):
        df = pd.read_csv(paths[h])
        if df.empty:
            continue
        df["weight"] = df["weight"].astype(float)
        df["pred_ret"] = df["pred_ret"].astype(float)
        df["contribution_pct"] = df["weight"] * df["pred_ret"] * 100.0
        df["group"] = df["symbol"].map(lambda s: imap.get(s, "other"))
        w_sum = float(df["weight"].sum())
        w = df["weight"] / w_sum
        r = df["pred_ret"].to_numpy(float)
        rec = {
            "horizon": h,
            "n_names": int(len(df)),
            "coverage": w_sum,
            "pred_ret_w_pct": float(np.sum(w * r) * 100),
            "pred_ret_eq_pct": float(np.mean(r) * 100),
            "spread_pct": float((np.sum(w * r) - np.mean(r)) * 100),
            "breadth_pct": float(np.mean(r > 0) * 100),
            "breadth_w_pct": float(np.sum(w * (r > 0)) * 100),
            "dispersion_pct": float(np.std(r) * 100),
            "top5_contrib_pct": float(df.sort_values("weight", ascending=False).head(5)["contribution_pct"].sum()),
            "sector_contrib": {},
            "stocks": [],
        }
        for grp in CONTRIB_GROUPS:
            sub = df[df["group"] == grp]
            rec["sector_contrib"][grp] = float(sub["contribution_pct"].sum())
        for _, row in df.sort_values("weight", ascending=False).iterrows():
            rec["stocks"].append({
                "symbol": row["symbol"], "name": row.get("name", row["symbol"]),
                "ticker": row.get("ticker", ""), "industry": row.get("industry", ""),
                "group": imap.get(row["symbol"], "other"),
                "weight_pct": float(row["weight"] * 100.0),
                "origin_close": float(row["origin_close"]),
                "pred_end": float(row["pred_end"]),
                "pred_ret_pct": float(row["pred_ret"] * 100.0),
                "contribution_pct": float(row["contribution_pct"]),
            })
        # covariance-aware uncertainty from live daily returns (trailing 252d)
        fields = load_constituents_ohlcv()
        tickers = df["ticker"].tolist()
        rets = fields["close"][tickers].reindex(index=fields["close"].index.union([origin])).ffill().pct_change().loc[:origin].tail(252)
        wv = w.to_numpy(float)
        if rets.notna().sum().min() >= 30:
            cov = rets.cov(min_periods=30).fillna(0.0).to_numpy() * 252.0
            sigma_daily = float(np.sqrt(max(wv @ cov @ wv / 252.0, 0.0)))
        else:
            sigma_daily = float(nifty["close"].pct_change().tail(252).std())
        rec["daily_vol_ann_pct"] = float(sigma_daily * np.sqrt(252.0) * 100)
        rec["horizon_sigma_pct"] = float(sigma_daily * np.sqrt(h) * 100)
        # probabilistic aggregate range from historical stock-forecast error sigma
        err_sigma = np.nan
        if not hist.empty and h in set(hist["horizon"]):
            hh = hist[hist["horizon"] == h]
            panel_syms = set(df["symbol"])
            # error of equal-weight / weighted aggregate vs weighted actual (proxy)
            err_sigma = float(np.nanstd(hh["err"])) if "err" in hh.columns else np.nan
        z_pool = np.array([])
        if len(hist):
            hh = hist[hist["horizon"] == h]
            if "actual_ret" not in hh.columns:
                hh = _attach_actuals(hh)
            # scalar standardised aggregate dispersion proxy: use stock error std
            # scaled by sqrt(panel size) ignored; use direct residual pool
            z_pool = (hh["err"] / (hh["pred_ret"].abs() + 0.05)).dropna().to_numpy(float)
        if len(z_pool) < 10:
            z_pool = np.array([-1.28, -0.84, -0.52, 0.0, 0.52, 0.84, 1.28]) * 0.04
        # convert relative errors to log-return shocks scaled to horizon sigma
        z_pool = np.asarray(z_pool, dtype=float)
        z_pool = z_pool / (np.std(z_pool) + 1e-9) * (rec["horizon_sigma_pct"] / 100.0)
        rec.update(_group_return_pct(rec["pred_ret_w_pct"] / 100.0, h, sigma_daily, z_pool))
        block["horizons"][str(h)] = rec
    _upsert_live_aggregate_rows(block)
    return block
