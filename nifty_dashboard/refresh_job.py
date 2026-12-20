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
IMPROVED_DIR = ROOT / "nifty_analysis" / "improved"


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
    # Score only pending/new headlines with the LLM (OpenCode Go); cached scores are reused.
    try:
        from nifty_improve.llm_sentiment import (
            build_daily_llm_features,
            merge_scores,
            score_headlines,
        )
        score_headlines(headlines=rescored[["date", "title", "source"]],
                        workers=4, batch_size=50)
        merged = merge_scores(rescored)
        build_daily_llm_features(merged, save=True)
        n_llm = int(merged["llm_sent"].notna().sum())
        print(f"LLM sentiment updated: {n_llm}/{len(merged)} headlines scored", flush=True)
    except Exception as exc:
        print(f"WARN: LLM sentiment scoring unavailable ({exc}); keeping cached LLM features", flush=True)
    return len(rescored), n_live


SOURCE_LABELS = {
    "nifty": "Nifty 50 daily prices",
    "sectors": "Sector indices",
    "macro": "Macro / cross-asset",
    "breadth": "Breadth & constituents",
    "options": "Options / F&O bhavcopy",
    "participant": "Participant-wise OI",
    "flows": "FPI / FII-DII flows",
    "news": "News headlines & sentiment",
    "llmnews": "LLM news sentiment (OpenCode Go)",
    "stocks": "Nifty 50 constituents (OHLCV & weights)",
    "alt": "Phase-3 alt data (global/ETF/F&O/options)",
    "stockfc": "Stock-level Kronos forecasts (live)",
    "stockagg": "Stock aggregation features",
    "forecast21": "V2 21d forecast",
    "forecast30": "V2 30d forecast",
    "forecast63": "63d forecast base path",
}


def mode_rebuild():
    step(1, 1, "Rebuilding dashboard from local caches")
    from nifty_dashboard.build_data import main as build_dashboard
    build_dashboard()


def mode_source(source: str):
    """Refresh one individual data or forecast source, then rebuild the dashboard."""
    if source not in SOURCE_LABELS:
        raise ValueError(f"Unknown source: {source}")
    total = 2
    step(1, total, f"Refreshing {SOURCE_LABELS[source]}")
    from nifty_improve.data import build_macro_data, build_sector_data, load_nifty_daily

    if source == "nifty":
        nifty = load_nifty_daily(extended=True, refresh=True)
        print(f"Nifty latest: {nifty.index[-1].date()} close {float(nifty['close'].iloc[-1]):,.2f}", flush=True)
        # warn if forecast caches now lag the new Nifty date
        try:
            from nifty_dashboard.build_data import _forecast_origin
            for p, label in [
                (IMPROVED_DIR / "v2" / "live" / "v2_forecast_21d.csv", "21d forecast"),
                (IMPROVED_DIR / "v2" / "live" / "v2_forecast_dec_jan.csv", "30d forecast"),
                (IMPROVED_DIR / "live" / "forecast_63d.csv", "63d forecast"),
            ]:
                if p.exists():
                    dfp = pd.read_csv(p, parse_dates=["date"])
                    org = _forecast_origin(pd.DatetimeIndex(dfp["date"]), nifty.index[-1])
                    if org < nifty.index[-1]:
                        print(f"WARN: {label} origin {org.date()} is behind Nifty latest "
                              f"{nifty.index[-1].date()} — refresh the forecast source(s) too.", flush=True)
        except Exception as exc:
            print(f"WARN: could not check forecast origin lag: {exc}", flush=True)
    else:
        nifty = load_nifty_daily(extended=True)
        if source == "sectors":
            sectors = build_sector_data(refresh=True)
            print(f"Sectors refreshed: {len(sectors)} indices", flush=True)
        elif source == "macro":
            macro = build_macro_data(refresh=True)
            print(f"Macro refreshed: {macro.shape}", flush=True)
        elif source == "breadth":
            from nifty_improve.breadth import build_breadth_features
            b = build_breadth_features(nifty["close"], refresh=True)
            print(f"Breadth refreshed: {b.shape}", flush=True)
        elif source == "options":
            from nifty_improve.derivatives import build_derivatives_features
            latest = list(nifty.index[-3:])
            recent = list(nifty.index[-60:])
            build_derivatives_features(latest, nifty, refresh=True, max_workers=4)
            build_derivatives_features(recent, nifty, refresh=False, max_workers=8)
            print(f"Options/futures features refreshed through {nifty.index[-1].date()}", flush=True)
        elif source == "participant":
            from nifty_improve.derivatives import build_participant_features
            p = build_participant_features([nifty.index[-1]], nifty.index, refresh=True, max_workers=4)
            print(f"Participant OI refreshed; rows in feature cache: {len(p)}", flush=True)
        elif source == "flows":
            from nifty_improve.derivatives import build_flow_features
            f = build_flow_features(refresh=True)
            print(f"Flows refreshed: {f.shape[0]} daily rows", flush=True)
        elif source == "news":
            n_total, n_live = refresh_news(nifty)
            print(f"News refreshed: {n_live} live items merged; total archive {n_total} headlines", flush=True)
        elif source == "llmnews":
            from nifty_improve.llm_sentiment import (
                build_daily_llm_features,
                merge_scores,
                score_headlines,
            )
            score_headlines(workers=4, batch_size=60)
            merged = merge_scores()
            daily = build_daily_llm_features(merged, save=True)
            n_llm = int(merged["llm_sent"].notna().sum())
            print(f"LLM news sentiment refreshed: {n_llm}/{len(merged)} headlines scored; "
                  f"daily features {daily.shape}", flush=True)
        elif source == "forecast21":
            run_script([sys.executable, str(ROOT / "nifty_v2_live_forecast.py"),
                        "--horizon", "21"], "21-day V2 live forecast")
        elif source == "forecast30":
            run_script([sys.executable, str(ROOT / "nifty_v2_live_forecast.py"),
                        "--horizon", "30", "--tag", "dec_jan"], "30-day V2 live forecast")
        elif source == "forecast63":
            run_script([sys.executable, str(ROOT / "nifty_live_forecast.py"),
                        "--horizon", "63", "--no-live-news"], "63-day live forecast")
        elif source == "stocks":
            from nifty_improve.constituents import (
                build_constituent_breadth,
                build_current_weights,
                build_universe_meta,
                download_constituents_ohlcv,
            )
            meta = build_universe_meta(refresh=True)
            print(f"Constituent universe: {len(meta)} symbols ever in Nifty 50 since 2007, "
                  f"{int(meta['current_member'].sum())} current, {int(meta['available'].sum())} with data", flush=True)
            fields = download_constituents_ohlcv(refresh=True)
            print(f"Constituent OHLCV downloaded: {fields['close'].shape}", flush=True)
            w = build_current_weights()
            print(f"Free-float weights built for {len(w)} current members; top-5 weight {w['weight'].head(5).sum():.1%}", flush=True)
            cb = build_constituent_breadth(refresh=True)
            print(f"Point-in-time constituent breadth rebuilt: {cb.shape}", flush=True)
            from nifty_improve.alt_data import build_all_alt_features
            build_all_alt_features(refresh=False)
            print("Merged constituent breadth into alt feature store.", flush=True)
        elif source == "stockfc":
            run_script([sys.executable, "-m", "nifty_improve.stock_forecasts",
                        "--mode", "live"], "Stock-level Kronos live forecasts (50 constituents)",
                       timeout=1200)
        elif source == "stockagg":
            from nifty_improve.stock_aggregation import (
                AGG_PATH,
                aggregate_history,
                build_live_constituent_block,
            )
            agg = aggregate_history()
            agg.to_csv(AGG_PATH, index=False)
            print(f"Stock aggregation features rebuilt: {agg.shape} -> {AGG_PATH.name}", flush=True)
            build_live_constituent_block()
            print("Live-origin aggregate rows refreshed from latest stock forecast snapshot.", flush=True)
        elif source == "alt":
            from nifty_improve.alt_data import build_all_alt_features
            alt = build_all_alt_features(refresh=True)
            print(f"Phase-3 alt features rebuilt: {alt.shape}", flush=True)
    step(2, total, "Rebuilding dashboard dataset")
    from nifty_dashboard.build_data import main as build_dashboard
    try:
        build_dashboard()
    except Exception:
        traceback.print_exc()
        raise
    print(f"Source refresh ({SOURCE_LABELS[source]}) completed successfully.", flush=True)


def mode_refetch():
    total = 12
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

    step(9, total, "Refreshing Nifty 50 constituent OHLCV, weights and point-in-time breadth")
    try:
        from nifty_improve.constituents import (
            build_constituent_breadth,
            build_current_weights,
            build_universe_meta,
            download_constituents_ohlcv,
        )
        build_universe_meta(refresh=True)
        fields = download_constituents_ohlcv(refresh=True)
        build_current_weights()
        cb = build_constituent_breadth(refresh=True)
        print(f"Constituents refreshed: {fields['close'].shape}; breadth {cb.shape}", flush=True)
    except Exception as exc:
        print(f"WARN: constituent refresh failed ({exc}); keeping cached constituent data", flush=True)

    step(10, total, "Refreshing Phase-3 alt data (global rates/risk, ETFs, stock F&O breadth, option tails, news uncertainty)")
    try:
        from nifty_improve.alt_data import build_all_alt_features
        alt = build_all_alt_features(dates=list(nifty.index[-5:]), refresh=True)
        print(f"Alt features rebuilt: {alt.shape}", flush=True)
    except Exception as exc:
        print(f"WARN: alt data refresh failed ({exc}); keeping cached alt features", flush=True)

    step(11, total, "Re-running live Kronos forecasts (stock-level 50 constituents, 63d base path, 21d V2 hedge, 30d horizon)")
    run_script([sys.executable, "-m", "nifty_improve.stock_forecasts", "--mode", "live"],
               "Stock-level Kronos live forecasts", timeout=1200)
    # 63d path for the 3-month horizon (writes improved/live/forecast_63d.csv)
    run_script([sys.executable, str(ROOT / "nifty_live_forecast.py"),
                "--horizon", "63", "--no-live-news"], "63-day live forecast")
    run_script([sys.executable, str(ROOT / "nifty_v2_live_forecast.py"),
                "--horizon", "21"], "21-day V2 live forecast")
    run_script([sys.executable, str(ROOT / "nifty_v2_live_forecast.py"),
                "--horizon", "30", "--tag", "dec_jan"], "30-day V2 live forecast (Dec/Jan)")

    step(12, total, "Rebuilding dashboard dataset")
    from nifty_dashboard.build_data import main as build_dashboard
    build_dashboard()
    print("Refetch completed successfully.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["rebuild", "refetch", "source"])
    parser.add_argument("--source", default=None)
    args = parser.parse_args()
    t0 = time.time()
    try:
        if args.mode == "rebuild":
            mode_rebuild()
        elif args.mode == "source":
            if not args.source:
                raise ValueError("--source is required for mode=source")
            mode_source(args.source)
        else:
            mode_refetch()
        print(f"DONE in {time.time()-t0:.1f}s", flush=True)
    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
