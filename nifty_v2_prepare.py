"""Prepare all V2 (options, participant OI, flows, breadth) data caches.

Usage:
    python nifty_v2_prepare.py
    python nifty_v2_prepare.py --refresh
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nifty_improve import ANALYSIS_DIR, IMPROVED_DIR
from nifty_improve.breadth import build_breadth_features
from nifty_improve.data import build_macro_data, build_sector_data, load_nifty_daily
from nifty_improve.derivatives import (
    build_derivatives_features,
    build_flow_features,
    build_participant_features,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()

    nifty = load_nifty_daily(extended=True, refresh=args.refresh)
    # origins: original 223 walk-forward origins + Nov/Dec case origins + latest bar
    origins = pd.read_csv(ANALYSIS_DIR / "overlay" / "meta.csv", parse_dates=["origin_date"])
    dates = set(pd.to_datetime(origins["origin_date"]).dt.normalize())
    dates |= {pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-30"),
              pd.Timestamp(nifty.index[-1].date())}
    dates = sorted(dates)
    print(f"Preparing V2 data for {len(dates)} dates (latest Nifty {nifty.index[-1].date()})")

    if args.refresh:
        sectors = build_sector_data(refresh=True)
        print(f"  sector indices refreshed: {len(sectors)}")
        macro = build_macro_data(refresh=True)
        print(f"  macro refreshed: {macro.shape}")
    b = build_breadth_features(nifty["close"], refresh=args.refresh)
    print(f"  breadth features: {b.shape}")
    d = build_derivatives_features(dates, nifty, refresh=args.refresh)
    print(f"  derivatives features: {d.shape}")
    poi = build_participant_features(dates, nifty.index, refresh=args.refresh)
    print(f"  participant features: {poi.shape}")
    flow = build_flow_features(refresh=args.refresh)
    print(f"  flow features: {flow.shape}")
    print(f"Saved under {IMPROVED_DIR.resolve()}")


if __name__ == "__main__":
    main()
