"""Regenerate full Kronos-base forecast paths for the 1m and 3m daily windows
so indicator-based overlays can be tested at path level.
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yfinance as yf

from model import Kronos, KronosPredictor, KronosTokenizer

OUT = Path("nifty_analysis/overlay")
OUT.mkdir(parents=True, exist_ok=True)
DATA_PATH = Path("nifty_analysis/nifty50_2007_2026.csv")
FORECASTS = Path("nifty_analysis/base_study/forecasts.csv")
FEATURES = ["open", "high", "low", "close", "volume", "amount"]
SEED = 42
CONTEXT = 256
MODEL_ID = "NeoQuasar/Kronos-base"
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-base"

TICKERS = {
    "vix": "^INDIAVIX",
    "spx": "^GSPC",
    "banknifty": "^NSEBANK",
    "usdinr": "INR=X",
    "crude": "CL=F",
    "us10y": "^TNX",
    "dxy": "DX-Y.NYB",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_external() -> pd.DataFrame:
    path = OUT / "external.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    frames = {}
    for name, ticker in TICKERS.items():
        df = yf.download(ticker, start="2007-01-01", end="2026-12-13",
                         progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        s = df["Close"].rename(name)
        s.index = pd.DatetimeIndex(s.index).tz_localize(None)
        frames[name] = s
    ext = pd.concat(frames, axis=1).sort_index().ffill()
    ext.to_csv(path)
    return ext


print("Loading Nifty data and external indicators...", flush=True)
df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
df.index.name = "timestamps"
ext = load_external()
ext = ext.reindex(df.index).ffill()

# Cache external feature columns on the Nifty calendar so the analysis script
# can rebuild everything from a single file.
ext["vix_chg5"] = ext["vix"].pct_change(5)
ext["spx_ret21"] = ext["spx"].pct_change(21)
ext["usdinr_ret21"] = ext["usdinr"].pct_change(21)
ext["crude_ret21"] = ext["crude"].pct_change(21)
ext["us10y_chg21"] = ext["us10y"].diff(21)
ext["dxy_ret21"] = ext["dxy"].pct_change(21)
ext["vix_pct"] = ext["vix"].rolling(252, min_periods=60).apply(
    lambda x: float((x[-1] > x[:-1]).mean()), raw=True)
ext.to_csv(OUT / "external_features.csv")

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=0, help="only regenerate the first N forecasts")
args = parser.parse_args()

plan = pd.read_csv(FORECASTS, parse_dates=["origin_date"])
plan = plan[(plan.timeframe == "daily") & plan.horizon.isin(["1m (21d)", "3m (63d)"])]
plan = plan.sort_values(["origin_date", "horizon_bars"]).reset_index(drop=True)
if args.limit:
    plan = plan.head(args.limit)
print(f"Forecasts to regenerate: {len(plan)}", flush=True)

print(f"Loading {MODEL_ID}...", flush=True)
tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
model = Kronos.from_pretrained(MODEL_ID)
predictor = KronosPredictor(model, tokenizer, max_context=512)

path_rows = []
meta_rows = []
start = time.time()
for n, row in enumerate(plan.itertuples(), start=1):
    h = int(row.horizon_bars)
    # In the base study, origin_date is the last history bar, so the first
    # future bar is one position later.
    i = df.index.searchsorted(row.origin_date) + 1
    hist = df.iloc[i - CONTEXT:i]
    future = df.iloc[i:i + h]
    if len(hist) != CONTEXT or len(future) != h:
        continue
    set_seed(SEED)
    pred = predictor.predict(
        df=hist[FEATURES],
        x_timestamp=hist.index.to_series(),
        y_timestamp=future.index.to_series(),
        pred_len=h,
        T=1.0,
        top_p=0.9,
        sample_count=3,
        verbose=False,
    )["close"].to_numpy(dtype=float)
    actual = future["close"].to_numpy(dtype=float)
    origin_close = float(hist["close"].iloc[-1])
    fid = f"{row.origin_date.date()}_{h}"
    for step, (dt, a, p) in enumerate(zip(future.index, actual, pred), start=1):
        path_rows.append({
            "forecast_id": fid, "origin_date": row.origin_date, "horizon": h,
            "step": step, "date": dt, "actual": a, "pred_base": p,
        })
    meta_rows.append({
        "forecast_id": fid, "origin_date": row.origin_date, "horizon": h,
        "horizon_label": row.horizon, "origin_close": origin_close,
        "actual_end": float(actual[-1]), "pred_end_base": float(pred[-1]),
    })
    if n % 10 == 0 or n == len(plan):
        elapsed = time.time() - start
        eta = elapsed / n * (len(plan) - n)
        print(f"  [{n}/{len(plan)}] {row.origin_date.date()} h={h} "
              f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m", flush=True)

paths = pd.DataFrame(path_rows)
meta = pd.DataFrame(meta_rows)
paths.to_csv(OUT / "paths.csv", index=False)
meta.to_csv(OUT / "meta.csv", index=False)
print(f"\nSaved {len(paths)} path rows for {len(meta)} forecasts to {OUT.resolve()}", flush=True)
