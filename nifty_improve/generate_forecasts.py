"""Generate and cache Kronos forecast paths for Nifty and sector indices.

Usage examples:
    python -m nifty_improve.generate_forecasts --asset nifty --tag nifty_med5 --bands
    python -m nifty_improve.generate_forecasts --asset banknifty --tag banknifty_med5
    python -m nifty_improve.generate_forecasts --asset niftyit --tag niftyit_med5

Forecast origins are the same 223 daily 1m/3m walk-forward windows used in
``nifty_analysis/overlay/meta.csv`` so results are directly comparable with the
original study.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ANALYSIS_DIR, IMPROVED_DIR
from .data import load_nifty_daily
from .features import load_market_bundle
from .modeling import ForecastConfig, KronosForecaster

FORECAST_DIR = IMPROVED_DIR / "forecasts"
ORIGINS_PATH = ANALYSIS_DIR / "overlay" / "meta.csv"


def load_origins(horizons: list[int] | None = None) -> pd.DataFrame:
    meta = pd.read_csv(ORIGINS_PATH, parse_dates=["origin_date"])
    if horizons:
        meta = meta[meta["horizon"].isin(horizons)]
    meta = meta.sort_values(["origin_date", "horizon"]).reset_index(drop=True)
    return meta[["origin_date", "horizon"]]


def load_asset_data(asset: str) -> pd.DataFrame:
    if asset == "nifty":
        return load_nifty_daily(extended=False)
    bundle = load_market_bundle(extended=False)
    key = asset
    if key not in bundle["sectors"]:
        raise ValueError(f"Unknown asset {asset!r}; choose nifty or one of {list(bundle['sectors'])}")
    df = bundle["sectors"][key].copy()
    df.index.name = "timestamps"
    return df


def generate(asset: str, tag: str, config: ForecastConfig, horizons: list[int] | None = None,
             return_bands: bool = False, limit: int = 0, device: str | None = None,
             model_id: str = "NeoQuasar/Kronos-base",
             tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base",
             eval_only: bool = False) -> None:
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = FORECAST_DIR / f"{asset}_{tag}_meta.csv"
    paths_path = FORECAST_DIR / f"{asset}_{tag}_paths.csv"
    if meta_path.exists() and paths_path.exists():
        print(f"[{asset}/{tag}] cached ({meta_path.name}); skipping", flush=True)
        return

    df = load_asset_data(asset)
    origins = load_origins(horizons)
    if eval_only:
        origins = origins[origins["origin_date"] >= pd.Timestamp("2018-01-01")].reset_index(drop=True)
    if limit:
        origins = origins.head(limit)
    print(f"[{asset}/{tag}] data rows={len(df)} origins={len(origins)} "
          f"context={config.context} samples={config.sample_count} "
          f"agg={config.sample_aggregate} T={config.temperature}", flush=True)

    print(f"  loading {model_id}...", flush=True)
    forecaster = KronosForecaster(model_id=model_id, tokenizer_id=tokenizer_id, device=device)
    print(f"  device={forecaster.device}", flush=True)

    path_rows = []
    meta_rows = []
    t0 = time.time()
    skipped = 0
    for n, row in enumerate(origins.itertuples(), start=1):
        h = int(row.horizon)
        origin_date = pd.Timestamp(row.origin_date)
        i = df.index.searchsorted(origin_date) + 1
        if i - config.context < 0 or i + h > len(df):
            skipped += 1
            continue
        hist = df.iloc[i - config.context:i]
        future = df.iloc[i:i + h]
        if len(hist) != config.context or len(future) != h:
            skipped += 1
            continue
        if return_bands:
            path_df, bands = forecaster.predict_path(
                hist, future.index, config, return_bands=True)
            pred = path_df["close"].to_numpy(dtype=float)
            p10 = bands["p10"].to_numpy(dtype=float)
            p50 = bands["p50"].to_numpy(dtype=float)
            p90 = bands["p90"].to_numpy(dtype=float)
        else:
            path_df = forecaster.predict_path(hist, future.index, config)
            pred = path_df["close"].to_numpy(dtype=float)
            p10 = p50 = p90 = None
        actual = future["close"].to_numpy(dtype=float)
        origin_close = float(hist["close"].iloc[-1])
        fid = f"{origin_date.date()}_{h}"
        for step, (dt, a, p) in enumerate(zip(future.index, actual, pred), start=1):
            rec = {
                "forecast_id": fid,
                "origin_date": origin_date,
                "horizon": h,
                "step": step,
                "date": dt,
                "actual": float(a),
                "pred": float(p),
            }
            if return_bands:
                rec.update({"p10": float(p10[step - 1]), "p50": float(p50[step - 1]),
                            "p90": float(p90[step - 1])})
            path_rows.append(rec)
        mrec = {
            "forecast_id": fid,
            "origin_date": origin_date,
            "horizon": h,
            "origin_close": origin_close,
            "actual_end": float(actual[-1]),
            "pred_end": float(pred[-1]),
            "path_mape": float(np.mean(np.abs(pred / actual - 1.0)) * 100.0),
            "end_dir_hit": int(np.sign(pred[-1] - origin_close) == np.sign(actual[-1] - origin_close)),
            "end_err_pct": float((pred[-1] / actual[-1] - 1.0) * 100.0),
        }
        if return_bands:
            mrec.update({
                "p10_end": float(p10[-1]), "p50_end": float(p50[-1]), "p90_end": float(p90[-1]),
                "range_covers_end": int(p10[-1] <= actual[-1] <= p90[-1]),
            })
        meta_rows.append(mrec)
        if n % 10 == 0 or n == len(origins):
            elapsed = time.time() - t0
            eta = elapsed / max(n - skipped, 1) * (len(origins) - n)
            print(f"  [{n}/{len(origins)}] {origin_date.date()} h={h} "
                  f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m", flush=True)

    pd.DataFrame(path_rows).to_csv(paths_path, index=False)
    pd.DataFrame(meta_rows).to_csv(meta_path, index=False)
    print(f"[{asset}/{tag}] saved {len(meta_rows)} forecasts, skipped={skipped} -> {paths_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Generate improved Kronos forecast caches")
    parser.add_argument("--asset", required=True, choices=["nifty", "banknifty", "niftyit", "auto",
                                                           "fmcg", "pharma", "metal", "realty", "energy"])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--sample-count", type=int, default=5)
    parser.add_argument("--aggregate", default="median", choices=["median", "mean"])
    parser.add_argument("--horizons", type=int, nargs="*", default=[21, 63])
    parser.add_argument("--bands", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-id", default="NeoQuasar/Kronos-base")
    parser.add_argument("--tokenizer-id", default="NeoQuasar/Kronos-Tokenizer-base")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    cfg = ForecastConfig(context=args.context, temperature=args.temperature,
                         top_p=args.top_p, sample_count=args.sample_count,
                         sample_aggregate=args.aggregate)
    generate(args.asset, args.tag, cfg, horizons=args.horizons or None,
             return_bands=args.bands, limit=args.limit, device=args.device,
             model_id=args.model_id, tokenizer_id=args.tokenizer_id,
             eval_only=args.eval_only)


if __name__ == "__main__":
    main()
