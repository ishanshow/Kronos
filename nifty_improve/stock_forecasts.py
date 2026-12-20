"""Batched stock-level Kronos forecasts for Nifty 50 constituents.

Modes
-----
history : forecast the top-N weighted constituents at every Nifty walk-forward
          origin (1m/3m) and save end-of-horizon predictions; supports resume.
cases   : forecast the Nov/Dec 2026 case origins for independent case checks.
live    : forecast all current 50 constituents at the latest Nifty close and
          save the live snapshot used by the dashboard / aggregation features.

The batched predictor runs all stocks of an origin in one GPU batch, which is
roughly 4x faster than sequential inference while preserving the same model,
context (256 bars) and sampling configuration as the Nifty V2 forecasts.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ANALYSIS_DIR, IMPROVED_DIR
from .constituents import (
    build_universe_meta,
    download_constituents_ohlcv,
    load_constituents_ohlcv,
    load_current_weights,
    membership_at,
)
from .data import load_nifty_daily
from .modeling import KronosForecaster, ForecastConfig, set_seed

OUT_DIR = IMPROVED_DIR / "stock_forecasts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_PATH = OUT_DIR / "stock_forecast_history.csv"
LIVE_DIR = IMPROVED_DIR / "live"
CASE_ORIGINS = [pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-30")]
FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def _panel_history(fields: dict[str, pd.DataFrame], ticker: str,
                   index: pd.DatetimeIndex, origin: pd.Timestamp,
                   context: int = 256) -> pd.DataFrame | None:
    """Build a clean OHLCV context ending at ``origin`` on the Nifty calendar."""
    if ticker not in fields["close"].columns:
        return None
    sub = {}
    for f in ["open", "high", "low", "close"]:
        s = fields[f][ticker].reindex(index).ffill(limit=3)
        sub[f] = s
    vol = fields["volume"][ticker].reindex(index).fillna(0.0)
    close = sub["close"]
    hist = pd.DataFrame({
        "open": sub["open"], "high": sub["high"], "low": sub["low"],
        "close": close, "volume": vol,
    })
    hist["amount"] = hist["close"] * hist["volume"]
    hist = hist.loc[:origin]
    if len(hist) < context:
        return None
    hist = hist.iloc[-context:]
    if hist["close"].isna().sum() > 5 or hist["close"].iloc[-1] <= 0:
        return None
    if (hist["close"].fillna(0) <= 0).any():
        return None
    # fill isolated missing OHLC bars from close; volume stays 0
    for c in ["open", "high", "low"]:
        hist[c] = hist[c].fillna(hist["close"])
    hist["high"] = hist[["high", "open", "close"]].max(axis=1)
    hist["low"] = hist[["low", "open", "close"]].min(axis=1)
    if hist[FEATURES].isna().any().any():
        return None
    return hist


def _forecast_batch(forecaster: KronosForecaster, jobs: list[dict],
                    origin: pd.Timestamp, h: int, seed: int) -> list[dict]:
    """Run one batched forecast and return result rows."""
    if not jobs:
        return []
    future_idx = pd.bdate_range(start=origin, periods=h + 1)[1:]
    y_ts = future_idx.to_series()
    df_list = [j["hist"][FEATURES] for j in jobs]
    x_list = [j["hist"].index.to_series() for j in jobs]
    y_list = [y_ts.copy() for _ in jobs]
    set_seed(seed)
    preds = forecaster.predictor.predict_batch(
        df_list, x_list, y_list, pred_len=h, T=1.0, top_p=0.9,
        sample_count=1, verbose=False)
    rows = []
    for job, pred_df in zip(jobs, preds):
        oc = float(job["hist"]["close"].iloc[-1])
        pe = float(pred_df["close"].iloc[-1])
        if not np.isfinite(pe) or pe <= 0:
            continue
        rows.append({
            "origin_date": pd.Timestamp(origin).strftime("%Y-%m-%d"),
            "horizon": int(h), "symbol": job["symbol"], "ticker": job["ticker"],
            "origin_close": oc, "pred_end": pe,
            "pred_ret": float(np.log(pe / oc)),
        })
    return rows


def load_history(path: Path = HISTORY_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["origin_date", "horizon", "symbol",
                                     "ticker", "origin_close", "pred_end",
                                     "pred_ret"])
    return pd.read_csv(path, parse_dates=["origin_date"])


def _append_history(rows: list[dict], path: Path = HISTORY_PATH) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False)


def _origins_for_history() -> list[tuple[pd.Timestamp, int]]:
    meta = pd.read_csv(ANALYSIS_DIR / "overlay" / "meta.csv", parse_dates=["origin_date"])
    pairs = sorted({(pd.Timestamp(r.origin_date).normalize(), int(r.horizon))
                    for r in meta.itertuples()})
    return pairs


def run_history(top_n: int = 15, device: str | None = None,
                max_origins: int = 0, context: int = 256) -> pd.DataFrame:
    """Batched Kronos forecasts for the top-N current constituents at all origins."""
    nifty = load_nifty_daily(extended=True)
    fields = load_constituents_ohlcv()
    meta = build_universe_meta()
    tick_map = dict(zip(meta["symbol"], meta["ticker"]))
    weights = load_current_weights()
    panel_symbols = weights["symbol"].head(top_n).tolist()

    pairs = _origins_for_history()
    existing = load_history()
    done = set()
    if len(existing):
        cnt = existing.groupby(["origin_date", "horizon"])["symbol"].nunique()
        for (od, h), n in cnt.items():
            # treat as done when the batch had at least 5 names (very early
            # origins can have fewer listed panel stocks)
            if n >= 5:
                done.add((pd.Timestamp(od).normalize(), int(h)))
    todo = [(o, h) for (o, h) in pairs if (o, h) not in done]
    if max_origins:
        todo = todo[:max_origins]
    print(f"[stocks/history] panel={panel_symbols} origins_todo={len(todo)}/{len(pairs)}", flush=True)
    if not todo:
        return existing

    forecaster = KronosForecaster(device=device)
    print(f"  device={forecaster.device}", flush=True)
    t0 = time.time()
    n_done = 0
    for origin, h in todo:
        active = membership_at(origin)
        jobs = []
        for sym in panel_symbols:
            if sym not in active:
                continue
            ticker = tick_map.get(sym)
            if not ticker:
                continue
            hist = _panel_history(fields, ticker, nifty.index, origin, context=context)
            if hist is None:
                continue
            jobs.append({"symbol": sym, "ticker": ticker, "hist": hist})
        rows = _forecast_batch(forecaster, jobs, origin, h,
                               seed=42 + int(pd.Timestamp(origin).value % 100000) + h)
        _append_history(rows)
        n_done += 1
        if n_done % 5 == 0 or n_done == len(todo):
            el = time.time() - t0
            eta = el / n_done * (len(todo) - n_done)
            print(f"  [{n_done}/{len(todo)}] {origin.date()} h={h} names={len(rows)} "
                  f"elapsed={el/60:.1f}m eta={eta/60:.1f}m", flush=True)
    return load_history()


def run_cases(top_n: int = 15, device: str | None = None, context: int = 256) -> pd.DataFrame:
    """Forecast case-validation origins (Nov/Dec 2026) for both horizons."""
    nifty = load_nifty_daily(extended=True)
    fields = load_constituents_ohlcv()
    meta = build_universe_meta()
    tick_map = dict(zip(meta["symbol"], meta["ticker"]))
    panel_symbols = load_current_weights()["symbol"].head(top_n).tolist()
    case_path = OUT_DIR / "stock_forecast_cases.csv"
    existing = pd.read_csv(case_path, parse_dates=["origin_date"]) if case_path.exists() else pd.DataFrame()
    done = set()
    if len(existing):
        for (od, h), g in existing.groupby(["origin_date", "horizon"]):
            if g["symbol"].nunique() >= 5:
                done.add((pd.Timestamp(od).normalize(), int(h)))
    forecaster = KronosForecaster(device=device)
    for origin in CASE_ORIGINS:
        for h in (21, 63):
            key = (pd.Timestamp(origin).normalize(), h)
            if key in done:
                continue
            active = membership_at(origin)
            jobs = []
            for sym in panel_symbols:
                if sym not in active:
                    continue
                ticker = tick_map.get(sym)
                if not ticker:
                    continue
                hist = _panel_history(fields, ticker, nifty.index, origin, context=context)
                if hist is None:
                    continue
                jobs.append({"symbol": sym, "ticker": ticker, "hist": hist})
            rows = _forecast_batch(forecaster, jobs, origin, h,
                                   seed=42 + int(pd.Timestamp(origin).value % 100000) + h)
            if rows:
                df = pd.DataFrame(rows)
                header = not case_path.exists()
                df.to_csv(case_path, mode="a", header=header, index=False)
                print(f"  case {origin.date()} h={h}: {len(rows)} names", flush=True)
    return pd.read_csv(case_path, parse_dates=["origin_date"]) if case_path.exists() else pd.DataFrame()


def run_live(device: str | None = None, context: int = 256,
             origin: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast all current Nifty 50 constituents at the latest close."""
    nifty = load_nifty_daily(extended=True)
    fields = load_constituents_ohlcv()
    meta = build_universe_meta()
    weights = load_current_weights().set_index("symbol")
    origin_ts = pd.Timestamp(origin).normalize() if origin else pd.Timestamp(nifty.index[-1]).normalize()
    forecaster = KronosForecaster(device=device)
    outs = []
    for h in (21, 63):
        jobs = []
        for sym in weights.index:
            ticker = meta.loc[meta["symbol"] == sym, "ticker"]
            if ticker.empty or pd.isna(ticker.iloc[0]):
                continue
            ticker = str(ticker.iloc[0])
            hist = _panel_history(fields, ticker, nifty.index, origin_ts, context=context)
            if hist is None:
                print(f"  warn: insufficient history for {sym} ({ticker})", flush=True)
                continue
            jobs.append({"symbol": sym, "ticker": ticker, "hist": hist})
        rows = _forecast_batch(forecaster, jobs, origin_ts, h,
                               seed=42 + int(origin_ts.value % 100000) + h)
        df = pd.DataFrame(rows)
        df["name"] = df["symbol"].map(meta.set_index("symbol")["company"])
        df["industry"] = df["symbol"].map(meta.set_index("symbol")["industry"])
        df["weight"] = df["symbol"].map(weights["weight"])
        df["pred_ret_pct"] = df["pred_ret"] * 100.0
        df = df.sort_values("weight", ascending=False).reset_index(drop=True)
        out_path = LIVE_DIR / f"stock_forecasts_{h}d.csv"
        df.to_csv(out_path, index=False)
        print(f"  live {h}d: {len(df)} stocks saved -> {out_path.name}", flush=True)
        outs.append(df)
    return outs[0], outs[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True,
                   choices=["history", "cases", "live", "all"])
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--device", default=None)
    p.add_argument("--max-origins", type=int, default=0)
    p.add_argument("--origin", default=None)
    args = p.parse_args()
    if args.mode in ("history", "all"):
        run_history(top_n=args.top, device=args.device, max_origins=args.max_origins)
    if args.mode in ("cases", "all"):
        run_cases(top_n=args.top, device=args.device)
    if args.mode in ("live", "all"):
        run_live(device=args.device, origin=args.origin)


if __name__ == "__main__":
    main()
