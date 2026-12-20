"""Prepare all V3 data caches (constituents, stock forecasts, Phase-3 alt data).

Typical flow:
    python nifty_v3_prepare.py                     # refresh constituents/alt features, rebuild aggregation
    python nifty_v3_prepare.py --stock-history     # also batched stock Kronos history (top-15; ~20 min GPU)
    python nifty_v3_prepare.py --stock-history --stock-cases --stock-live
    python nifty_v3_backtest.py                    # causal walk-forward retest + report
    python -m nifty_dashboard.build_data           # rebuild dashboard

All steps are resumable: stock history skips origins already present in
``nifty_analysis/improved/stock_forecasts/stock_forecast_history.csv`` and the
NSE bhavcopy / Yahoo caches are incremental.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from nifty_improve import IMPROVED_DIR
from nifty_improve.alt_data import build_all_alt_features
from nifty_improve.constituents import (
    build_constituent_breadth,
    build_current_weights,
    build_universe_meta,
    download_constituents_ohlcv,
)
from nifty_improve.stock_aggregation import (
    AGG_PATH,
    aggregate_history,
    build_live_constituent_block,
)
from nifty_improve.stock_forecasts import run_cases, run_history, run_live


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true",
                   help="Refetch constituent universe/OHLCV and Phase-3 alt data")
    p.add_argument("--top", type=int, default=15, help="Top-N panel for historical stock forecasts")
    p.add_argument("--stock-history", action="store_true", help="Run/resume batched stock Kronos history")
    p.add_argument("--stock-cases", action="store_true", help="Run Nov/Dec 2026 case stock forecasts")
    p.add_argument("--stock-live", action="store_true", help="Run live 50-constituent stock forecasts")
    p.add_argument("--device", default=None)
    p.add_argument("--max-origins", type=int, default=0)
    args = p.parse_args()
    t0 = time.time()

    if args.refresh or not (IMPROVED_DIR / "constituents_ohlcv" / "close.csv").exists():
        print("== 1. Constituent universe, OHLCV, weights and point-in-time breadth ==", flush=True)
        meta = build_universe_meta(refresh=True)
        print(f"  universe: {len(meta)} symbols, {int(meta['available'].sum())} with data, "
              f"{int(meta['current_member'].sum())} current", flush=True)
        fields = download_constituents_ohlcv(refresh=True)
        print(f"  OHLCV: {fields['close'].shape}", flush=True)
        w = build_current_weights()
        print(f"  weights: {len(w)} current members, top-15 weight {w['weight'].head(15).sum():.1%}", flush=True)
        cb = build_constituent_breadth(refresh=True)
        print(f"  constituent breadth: {cb.shape}", flush=True)

    print("== 2. Phase-3 alt data (global rates/risk, ETFs, stock F&O, option surface, news uncertainty) ==", flush=True)
    nifty = pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv", index_col=0, parse_dates=True)
    if args.stock_history:
        print("== 3. Batched stock-level Kronos history ==", flush=True)
        h = run_history(top_n=args.top, device=args.device, max_origins=args.max_origins)
        print(f"  stock forecast history rows: {len(h)}", flush=True)
    if args.stock_cases:
        print("== 4. Batched stock-level Kronos cases (Nov/Dec 2026) ==", flush=True)
        c = run_cases(top_n=args.top, device=args.device)
        print(f"  case forecast rows: {len(c)}", flush=True)
    if args.stock_live:
        print("== 5. Batched stock-level Kronos live (50 constituents) ==", flush=True)
        d21, d63 = run_live(device=args.device)
        print(f"  live stock forecasts: 21d={len(d21)}, 63d={len(d63)}", flush=True)

    # Refresh recent stock-derivative dates plus all default origins when --refresh
    recent = list(nifty.index[-5:]) if not args.refresh else None
    alt = build_all_alt_features(dates=recent, refresh=args.refresh)
    print(f"  alt features: {alt.shape} (latest {alt.index[-1].date()})", flush=True)

    print("== 6. Stock aggregation features ==", flush=True)
    agg = aggregate_history()
    agg.to_csv(AGG_PATH, index=False)
    print(f"  aggregation rows: {len(agg)} -> {AGG_PATH.name}", flush=True)
    live_block = build_live_constituent_block()
    if live_block:
        for hk, hv in live_block["horizons"].items():
            print(f"  live {hk}d aggregate: weighted pred {hv['pred_ret_w_pct']:+.2f}% "
                  f"(breadth {hv['breadth_pct']:.1f}%, coverage {hv['coverage']:.1%})", flush=True)
    print(f"V3 preparation done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
