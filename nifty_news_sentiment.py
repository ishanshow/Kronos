"""Fetch market news, score sentiment and measure its impact on Nifty 50.

Examples:
    # Fetch historical headlines from Google News RSS (resumable, cached monthly)
    python nifty_news_sentiment.py fetch --start 2012-01-01
    # Build daily features + impact analysis
    python nifty_news_sentiment.py analyze
    # Show the latest headlines and their sentiment (live, no cache needed)
    python nifty_news_sentiment.py live
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nifty_improve.data import load_nifty_daily
from nifty_improve.news import (
    HEADLINES_PATH,
    NEWS_DAILY_PATH,
    NEWS_IMPACT_PATH,
    analyze_news_impact,
    build_daily_news_features,
    fetch_historical_news,
    fetch_live_news,
)


def cmd_fetch(args):
    df = fetch_historical_news(start=args.start, end=args.end, refresh=args.refresh,
                               sleep=args.sleep)
    print(f"Headlines available: {len(df)}")
    if len(df):
        print(f"Date range: {df['date'].min().date()} -> {df['date'].max().date()}")
        print(f"Mean sentiment: {df['sent_norm'].mean():+.3f}, "
              f"positive share: {(df['sent_norm'] > 0).mean() * 100:.1f}%")


def cmd_analyze(args):
    if HEADLINES_PATH.exists():
        from nifty_improve.news import rescore_headlines
        items = rescore_headlines()
    else:
        items = fetch_historical_news()
    daily = build_daily_news_features(items)
    print(f"Daily news feature rows: {len(daily)}")
    nifty = load_nifty_daily(extended=False)
    impact = analyze_news_impact(nifty["close"], daily)
    print("\n=== News impact: lag-1 feature vs forward Nifty returns ===")
    if len(impact):
        top = impact.reindex(impact["rank_ic"].abs().sort_values(ascending=False).index)
        print(top.head(20).round(4).to_string(index=False))
        print(f"\nSaved to {NEWS_IMPACT_PATH.resolve()}")


def cmd_live(args):
    df = fetch_live_news()
    if df.empty:
        print("No live headlines fetched.")
        return
    print(f"Fetched {len(df)} live headlines (latest: {df['published'].max()})")
    print(f"Mean sentiment (latest day): {df[df['date'] == df['date'].max()]['sent_norm'].mean():+.3f}")
    cols = ["published", "source", "sent_norm", "title"]
    print(df[cols].head(args.limit).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description="Nifty news sentiment pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="Fetch and cache historical headlines")
    f.add_argument("--start", default="2012-01-01")
    f.add_argument("--end", default=None)
    f.add_argument("--refresh", action="store_true")
    f.add_argument("--sleep", type=float, default=0.8)
    f.set_defaults(func=cmd_fetch)

    a = sub.add_parser("analyze", help="Build daily news features and impact stats")
    a.set_defaults(func=cmd_analyze)

    l = sub.add_parser("live", help="Fetch and score latest headlines")
    l.add_argument("--limit", type=int, default=20)
    l.set_defaults(func=cmd_live)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
