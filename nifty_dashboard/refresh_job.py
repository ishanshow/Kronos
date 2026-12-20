"""Background data refresh / refetch worker for the dashboard.

Modes:
  rebuild  - rebuild static/data.json from existing local caches (fast)
  refetch  - refresh all external sources (Yahoo, NSE bhavcopy, participant OI,
             NSDL/ChartMine flows, live news RSS), rerun live Kronos forecasts
             (21d, 30d, 63d) and rebuild the dashboard dataset.

Progress protocol on stdout:
  STEP|<current>|<total>|<label>
  LOG|message (regular print lines are also shown in the job log)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def step(n: int, total: int, label: str):
    print(f"STEP|{n}|{total}|{label}", flush=True)


def run_script(args: list[str], label: str, timeout: int = 900):
    """Run a repository script as a subprocess, stream its output to the job log."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    print(f"$ {' '.join(args)}", flush=True)
    start = time.time()
    proc = subprocess.run(args, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, timeout=timeout, encoding="utf-8", errors="replace")
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if out:
        for line in out.splitlines()[-80:]:
            print(line, flush=True)
    if proc.returncode != 0:
        tail = "\n".join((err or out).splitlines()[-40:])
        raise RuntimeError(f"{label} failed (exit {proc.returncode}):\n{tail}")
    print(f"[ok] {label} completed in {time.time()-start:.1f}s", flush=True)


def refresh_news(nifty: pd.DataFrame) -> tuple[int, int]:
    """Fetch live RSS headlines, merge with cached archive, rescore and rebuild daily features."""
    from nifty_improve.news import (
        HEADLINES_PATH,
        analyze_news_impact,
        build_daily_news_features,
        fetch_live_news,
        rescore_headlines,
    )
    live = fetch_live_news()
    cols = ["date", "title", "source", "link", "published", "query_tag",
            "score", "sent_norm", "pos_hits", "neg_hits", "events"]
    if HEADLINES_PATH.exists():
        hist = pd.read_csv(HEADLINES_PATH, parse_dates=["date"])
        for c in cols:
            if c not in hist.columns:
                hist[c] = ""
    else:
        hist = pd.DataFrame(columns=cols)
    if live is not None and len(live):
        live = live.copy()
        live["date"] = pd.to_datetime(live["date"]).dt.tz_localize(None).dt.normalize()
        for c in cols:
            if c not in live.columns:
                live[c] = ""
        live = live[cols]
        combined = pd.concat([hist[cols], live], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "title", "source"], keep="last")
        combined = combined.sort_values(["date", "title"]).reset_index(drop=True)
        rescored = rescore_headlines(combined)
        n_live = len(live)
    else:
        rescored = rescore_headlines(hist[cols])
        n_live = 0
        print("WARN: live news feed returned no items; using cached archive", flush=True)
    daily = build_daily_news_features(rescored, save=True)
    try:
        analyze_news_impact(nifty["close"], daily, save=True)
    except Exception as exc:
        print(f"WARN: news impact analysis failed: {exc}", flush=True)
    return len(rescored), n_live


def mode_rebuild():
    step(1, 1, "Rebuilding dashboard from local caches")
    from nifty_dashboard.build_data import main as build_dashboard
    build_dashboard()


def mode_refetch():
    total = 10
    step(1, total, "Refreshing Nifty 50 daily prices & volume repair")
    from nifty_improve.data import (
        build_macro_data,
        build_sector_data,
        load_nifty_daily,
    )
    nifty = load_nifty_daily(extended=True, refresh=True)
    last_date = nifty.index[-1]
    print(f"Nifty latest: {last_date.date()} close {float(nifty['close'].iloc[-1]):,.2f}", flush=True)

    step(2, total, "Refreshing sector indices (Bank, IT, Auto, FMCG, Pharma, Metal, Realty, Energy)")
    try:
        sectors = build_sector_data(refresh=True)
        print(f"Sectors refreshed: {len(sectors)} indices; latest {max(v.index[-1] for v in sectors.values()).date()}", flush=True)
    except Exception as exc:
        print(f"WARN: sector refresh failed ({exc}); keeping cached sectors", flush=True)

    step(3, total, "Refreshing macro / global cross-asset series")
    try:
        macro = build_macro_data(refresh=True)
        print(f"Macro refreshed: {len(macro)} rows x {len(macro.columns)} columns", flush=True)
    except Exception as exc:
        print(f"WARN: macro refresh failed ({exc}); keeping cached macro", flush=True)

    step(4, total, "Refreshing Nifty 50 constituent breadth & Midcap 50 data")
    try:
        from nifty_improve.breadth import build_breadth_features
        b = build_breadth_features(nifty["close"], refresh=True)
        print(f"Breadth refreshed: {b.shape[0]} rows x {b.shape[1]} features", flush=True)
    except Exception as exc:
        print(f"WARN: breadth refresh failed ({exc}); keeping cached breadth", flush=True)

    step(5, total, "Refreshing NSE F&O bhavcopy (options & index futures)")
    try:
        from nifty_improve.derivatives import build_derivatives_features
        recent = list(nifty.index[-60:])
        latest = list(nifty.index[-3:])
        build_derivatives_features(latest, nifty, refresh=True, max_workers=4)
        build_derivatives_features(recent, nifty, refresh=False, max_workers=8)
        print(f"Option/futures features refreshed through {last_date.date()}", flush=True)
    except Exception as exc:
        print(f"WARN: option bhavcopy refresh failed ({exc}); keeping cached derivatives", flush=True)

    step(6, total, "Refreshing NSE participant-wise open interest (FII/DII/Pro/Client)")
    try:
        from nifty_improve.derivatives import build_participant_features
        p = build_participant_features([last_date], nifty.index, refresh=True, max_workers=4)
        print(f"Participant OI refreshed; rows in feature cache: {len(p)}", flush=True)
    except Exception as exc:
        print(f"WARN: participant OI refresh failed ({exc}); keeping cached positioning", flush=True)

    step(7, total, "Refreshing FPI and FII/DII cash flow data")
    try:
        from nifty_improve.derivatives import build_flow_features
        f = build_flow_features(refresh=True)
        print(f"Flows refreshed: {f.shape[0]} daily rows", flush=True)
    except Exception as exc:
        print(f"WARN: flow refresh failed ({exc}); keeping cached flows", flush=True)

    step(8, total, "Fetching live RSS news, rescoring headlines and rebuilding daily features")
    try:
        n_total, n_live = refresh_news(nifty)
        print(f"News refreshed: {n_live} live items merged; total archive {n_total} headlines", flush=True)
    except Exception as exc:
        print(f"WARN: news refresh failed ({exc}); keeping cached news", flush=True)

    step(9, total, "Re-running live Kronos forecasts (63d base path, 21d V2 hedge, 30d horizon)")
    # 63d path for the 3-month horizon (writes improved/live/forecast_63d.csv)
    run_script([sys.executable, str(ROOT / "nifty_live_forecast.py"),
                "--horizon", "63", "--no-live-news"], "63-day live forecast")
    run_script([sys.executable, str(ROOT / "nifty_v2_live_forecast.py"),
                "--horizon", "21"], "21-day V2 live forecast")
    run_script([sys.executable, str(ROOT / "nifty_v2_live_forecast.py"),
                "--horizon", "30", "--tag", "dec_jan"], "30-day V2 live forecast (Dec/Jan)")

    step(10, total, "Rebuilding dashboard dataset")
    from nifty_dashboard.build_data import main as build_dashboard
    build_dashboard()
    print("Refetch completed successfully.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["rebuild", "refetch"])
    args = parser.parse_args()
    t0 = time.time()
    try:
        if args.mode == "rebuild":
            mode_rebuild()
        else:
            mode_refetch()
        print(f"DONE in {time.time()-t0:.1f}s", flush=True)
    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
