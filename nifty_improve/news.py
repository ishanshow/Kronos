"""News fetching and finance-aware sentiment scoring for Indian equities.

Sources
-------
* Historical headlines: Google News RSS with ``after:`` / ``before:`` date
  operators (monthly chunks, cached to disk so the fetch is resumable).
* Live headlines: Google News RSS plus direct market RSS feeds from Economic
  Times, Moneycontrol, Business Standard, LiveMint and The Hindu BusinessLine.

The sentiment model is a transparent rule-based finance lexicon with negation,
intensifier and India-specific phrase handling (RBI policy, FII/DII flows,
rupee, crude, inflation, earnings, global risk events).  It requires no
external NLP dependency and can be audited headline by headline.
"""

from __future__ import annotations

import hashlib
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from . import IMPROVED_DIR

NEWS_CACHE = IMPROVED_DIR / "news_cache"
HEADLINES_PATH = IMPROVED_DIR / "news_headlines.csv"
NEWS_DAILY_PATH = IMPROVED_DIR / "news_daily.csv"
NEWS_IMPACT_PATH = IMPROVED_DIR / "news_impact.csv"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KronosNiftyResearch/1.0"

DIRECT_FEEDS = {
    "Economic Times": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Moneycontrol": "https://www.moneycontrol.com/rss/marketreports.xml",
    "Business Standard": "https://www.business-standard.com/rss/markets-106.rss",
    "LiveMint": "https://www.livemint.com/rss/markets",
    "BusinessLine": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
}

LIVE_QUERIES = [
    "Nifty OR Sensex OR \"Indian stock market\"",
    "\"Nifty Bank\" OR \"Nifty IT\" OR \"Nifty 50\"",
    "RBI OR rupee OR FII OR DII India markets",
]

HISTORICAL_QUERIES = [
    ("market", "Nifty OR Sensex OR \"Indian stock market\""),
    ("drivers", "\"Nifty Bank\" OR \"Nifty IT\" OR RBI OR rupee OR FII OR DII"),
]

# --------------------------------------------------------------------------
# Finance lexicon
# --------------------------------------------------------------------------
POSITIVE = {
    "surge": 2.0, "surges": 2.0, "surged": 2.0, "rally": 2.0, "rallies": 2.0,
    "rallied": 2.0, "gain": 1.0, "gains": 1.0, "gained": 1.0, "rise": 1.0,
    "rises": 1.0, "rose": 1.0, "jump": 1.8, "jumps": 1.8, "jumped": 1.8,
    "soar": 2.2, "soars": 2.2, "soared": 2.2, "climb": 1.2, "climbs": 1.2,
    "climbed": 1.2, "rebound": 1.8, "rebounds": 1.8, "rebounded": 1.8,
    "recover": 1.2, "recovers": 1.2, "recovered": 1.2, "recovery": 1.2,
    "upbeat": 1.2, "optimism": 1.5, "optimistic": 1.2, "bullish": 2.0,
    "record": 1.0, "profit": 1.0, "profits": 1.0, "growth": 0.8,
    "strong": 1.0, "stronger": 1.0, "strongest": 1.2, "beat": 1.2,
    "beats": 1.2, "upgrade": 1.2, "upgrades": 1.2, "upgraded": 1.2,
    "buying": 1.0, "inflow": 1.2, "inflows": 1.2, "boost": 1.2,
    "boosts": 1.2, "boosted": 1.2, "advance": 0.8, "advances": 0.8,
    "gainers": 1.2, "cheer": 1.0, "hopes": 0.8, "positive": 0.8,
    "outperform": 1.2, "breakout": 1.5, "support": 0.4, "green": 0.8,
    "expansion": 0.8, "expands": 0.8, "dividend": 0.5, "robust": 1.0,
    "higher": 0.5, "up": 0.4, "tops": 0.6, "firm": 0.5,
    "supported": 0.5, "upside": 0.8, "adds": 0.5, "extends": 0.4,
    "outshines": 1.0, "rallies": 2.0, "spurt": 1.2, "spurts": 1.2,
}

NEGATIVE = {
    "plunge": 2.2, "plunges": 2.2, "plunged": 2.2, "crash": 2.5, "crashes": 2.5,
    "crashed": 2.5, "slump": 2.0, "slumps": 2.0, "slumped": 2.0, "tumble": 2.0,
    "tumbles": 2.0, "tumbled": 2.0, "fall": 1.0, "falls": 1.0, "fell": 1.0,
    "drop": 1.0, "drops": 1.0, "dropped": 1.0, "decline": 1.0, "declines": 1.0,
    "declined": 1.0, "slide": 1.0, "slides": 1.0, "slid": 1.0, "sink": 1.8,
    "sinks": 1.8, "sank": 1.8, "selloff": 2.0, "sell-offs": 2.0, "sell-off": 2.0,
    "loss": 1.0, "losses": 1.0, "weak": 1.0, "weaker": 1.0, "weakness": 1.0,
    "fear": 1.2, "fears": 1.2, "panic": 2.0, "bearish": 2.0, "downgrade": 1.2,
    "downgrades": 1.2, "downgraded": 1.2, "selling": 1.0, "outflow": 1.2,
    "outflows": 1.2, "recession": 2.0, "crisis": 2.0, "war": 1.8, "tariff": 1.0,
    "tariffs": 1.0, "sanction": 1.0, "sanctions": 1.0, "default": 2.0,
    "losers": 1.2, "negative": 0.8, "uncertain": 0.8, "uncertainty": 0.8,
    "caution": 0.8, "pressure": 0.8, "pressured": 1.0, "drag": 1.0,
    "drags": 1.0, "worries": 1.0, "concern": 0.8, "concerns": 0.8,
    "correction": 1.0, "corrects": 0.8, "corrected": 0.8, "downturn": 1.5,
    "slowdown": 1.3, "slows": 1.0, "contract": 1.2, "contracts": 1.2,
    "contracting": 1.3, "contraction": 1.5, "miss": 1.0, "misses": 1.2,
    "missed": 1.2, "plummet": 2.4, "plummets": 2.4, "plummeted": 2.4,
    "hammered": 1.8, "tanked": 2.0, "tank": 2.0, "erased": 1.2, "erases": 1.2,
    "lower": 0.5, "down": 0.4, "sheds": 0.8, "weighs": 0.6, "capped": 0.5,
    "profit-booking": 1.0, "profitbooking": 1.0, "bleed": 1.0, "bleeds": 1.0,
    "wipes": 0.8, "wiped": 0.8, "drifted": 0.6, "erosion": 1.0, "subdued": 0.6,
    "muted": 0.4, "jitters": 1.0, "jittery": 1.0, "selloffs": 2.0,
}

INTENSIFIERS = {
    "sharply": 1.5, "steep": 1.3, "steeply": 1.4, "massive": 1.5, "massively": 1.5,
    "heavily": 1.4, "huge": 1.4, "big": 1.2, "major": 1.2, "deep": 1.2,
    "slightly": 0.5, "marginally": 0.5, "mildly": 0.5, "firmly": 1.2,
    "record": 1.2, "dramatic": 1.4, "dramatically": 1.4, "significantly": 1.3,
}

NEGATORS = {
    "no", "not", "never", "without", "unlikely", "fails", "fail", "failed",
    "deny", "denies", "denied", "avoid", "avoids", "halted", "halts", "lack",
    "lacks", "doubt", "unable",
}

PHRASE_PATTERNS = [
    (r"\b(rate|repo rate)\s+cut\b|\brate cut\b|\bcuts?\s+(repo\s+)?rates?\b", 2.0, "rate_cut"),
    (r"\b(rate|repo rate)\s+hike\b|\brate hike\b|\bhikes?\s+(repo\s+)?rates?\b", -2.0, "rate_hike"),
    (r"\b(fii|foreign investors?|fpis?)\s+(buy|buying|bought|net buyers?|inflow\w*)\b", 1.5, "fii_buy"),
    (r"\b(fii|foreign investors?|fpis?)\s+(sell|selling|sold|net sellers?|outflow\w*|sell-?off\w*)\b", -1.5, "fii_sell"),
    (r"\bdii\s+(buy|buying|bought|net buyers?|inflow\w*)\b", 1.0, "dii_buy"),
    (r"\bdii\s+(sell|selling|sold|net sellers?|outflow\w*)\b", -1.0, "dii_sell"),
    (r"\brupee\s+(rise|rises|rose|gain\w*|strengthen\w*|appreciat\w*)\b", 1.0, "rupee_up"),
    (r"\brupee\s+(fall\w*|slip\w*|weaken\w*|depreciat\w*|record low|fresh low)\b", -1.0, "rupee_down"),
    (r"\b(crude|oil|brent)\s+(fall\w*|slump\w*|drop\w*|decline\w*|slide\w*|eases?)\b", 1.0, "oil_down"),
    (r"\b(crude|oil|brent)\s+(rise\w*|rose|surge\w*|jump\w*|spike\w*|rally\w*|climb\w*)\b", -1.0, "oil_up"),
    (r"\binflation\s+(ease\w*|eased|cool\w*|fall\w*|drop\w*|decline\w*|soften\w*)\b", 1.5, "inflation_down"),
    (r"\binflation\s+(rise\w*|rose|jump\w*|surge\w*|hot|high|accelerat\w*|firm\w*)\b", -1.5, "inflation_up"),
    (r"\b(gdp|growth)\s+(beat\w*|accelerat\w*|rise\w*|rose|strong\w*)\b", 1.0, "growth_up"),
    (r"\b(gdp|growth)\s+(slow\w*|slump\w*|contract\w*|fall\w*|fell|weak\w*)\b", -1.0, "growth_down"),
    (r"\b(earnings|profit|results|revenue)\s+(beat\w*|surge\w*|jump\w*|rise\w*|rose|strong\w*)\b", 1.4, "earnings_up"),
    (r"\b(earnings|profit|results|revenue)\s+(miss\w*|fall\w*|fell|slump\w*|decline\w*|drop\w*|weak\w*)\b", -1.4, "earnings_down"),
    (r"\b(record high|all-time high|lifetime high|fresh high|52-week high)\b", 2.0, "high"),
    (r"\b(record low|all-time low|lifetime low|fresh low|52-week low)\b", -2.0, "low"),
    (r"\b(war|conflict|terror\w*|attack\w*|pandemic|lockdown|geopolitical)\b", -1.5, "global_risk"),
    (r"\b(rbi|fed)\s+(hold\w*|pause\w*|status quo)\b", 0.5, "policy_hold"),
    (r"\b(budget|stimulus|reform\w*|infrastructure spending)\b", 0.6, "policy_support"),
    (r"\b(probe|raid|investigation|fraud|scam|penalty|fine)\b", -1.2, "legal_risk"),
    (r"\b(upgrade\w*|target price raised|buy rating|outperform rating)\b", 1.2, "analyst_up"),
    (r"\b(downgrade\w*|target price cut|sell rating|underperform rating)\b", -1.2, "analyst_down"),
]

EVENT_KEYS = [
    "rate_cut", "rate_hike", "fii_buy", "fii_sell", "rupee_up", "rupee_down",
    "oil_up", "oil_down", "inflation_up", "inflation_down", "earnings_up",
    "earnings_down", "global_risk", "policy_hold", "policy_support", "legal_risk",
]

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z'\-]*")


def score_headline(text: str) -> dict:
    """Score a headline with the finance lexicon and phrase rules.

    Returns raw score, normalised score in [-1, 1], positive/negative hit
    counts and a set of event tags.
    """
    if not isinstance(text, str) or not text.strip():
        return {"score": 0.0, "sent_norm": 0.0, "pos_hits": 0, "neg_hits": 0,
                "events": []}
    text_l = text.lower()
    tokens = TOKEN_RE.findall(text_l)
    score = 0.0
    pos_hits = 0
    neg_hits = 0
    for i, tok in enumerate(tokens):
        weight = POSITIVE.get(tok, 0.0)
        sign = 1.0
        if weight == 0.0:
            weight = NEGATIVE.get(tok, 0.0)
            if weight == 0.0:
                continue
            sign = -1.0
        # look back up to 3 tokens for negation / intensifiers
        prev = tokens[max(0, i - 3):i]
        if any(p in NEGATORS for p in prev):
            sign *= -1.0
        mult = 1.0
        for p in prev:
            mult *= INTENSIFIERS.get(p, 1.0)
        score += sign * weight * mult
        if sign > 0:
            pos_hits += 1
        else:
            neg_hits += 1

    events: list[str] = []
    for pattern, delta, tag in PHRASE_PATTERNS:
        if re.search(pattern, text_l):
            # Phrase rules complement token evidence; scale down when the
            # same event already has strong lexical evidence.
            score += delta * 0.6
            if tag in EVENT_KEYS:
                events.append(tag)

    # "Nifty/Sensex up X pts" style numeric direction cues
    for m in re.finditer(r"\b(sensex|nifty(?:\s*50)?)\b[^.]{0,40}?\b(up|gain\w*|rise\w*|rose|advance\w*|jump\w*|surge\w*)\b", text_l):
        score += 0.8
        pos_hits += 1
    for m in re.finditer(r"\b(sensex|nifty(?:\s*50)?)\b[^.]{0,40}?\b(down|fall\w*|fell|drop\w*|slip\w*|decline\w*|slide\w*|tank\w*)\b", text_l):
        score -= 0.8
        neg_hits += 1

    sent_norm = float(np.tanh(score / 3.0))
    return {
        "score": float(score),
        "sent_norm": sent_norm,
        "pos_hits": int(pos_hits),
        "neg_hits": int(neg_hits),
        "events": sorted(set(events)),
    }


# --------------------------------------------------------------------------
# RSS fetching
# --------------------------------------------------------------------------
def _parse_rss(xml_text: str, source_hint: str = "") -> list[dict]:
    try:
        soup = BeautifulSoup(xml_text, "xml")
    except Exception:
        soup = BeautifulSoup(xml_text, "html.parser")
    rows = []
    entries = soup.find_all(["item", "entry"])
    for it in entries:
        title_el = it.find("title")
        title = title_el.get_text(" ", strip=True) if title_el else ""
        if not title:
            continue
        pub_el = it.find("pubDate") or it.find("published") or it.find("updated")
        pub_raw = pub_el.get_text(strip=True) if pub_el else ""
        pub_ts = pd.to_datetime(pub_raw, errors="coerce", utc=True)
        if pd.isna(pub_ts):
            pub_ts = pd.NaT
        link_el = it.find("link")
        link = ""
        if link_el is not None:
            link = link_el.get_text(strip=True) or link_el.get("href", "")
        source_el = it.find("source")
        source = source_el.get_text(strip=True) if source_el else source_hint
        desc_el = it.find("description") or it.find("summary")
        desc = desc_el.get_text(" ", strip=True) if desc_el else ""
        rows.append({
            "title": title,
            "description": desc[:300],
            "link": link,
            "source": source,
            "published": pub_ts,
        })
    return rows


def _google_rss_url(query: str) -> str:
    return ("https://news.google.com/rss/search?q=" + urllib.parse.quote(query)
            + "&hl=en-IN&gl=IN&ceid=IN:en")


def _get(url: str, timeout: int = 25) -> str | None:
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        if r.status_code == 200 and len(r.content) > 0:
            return r.text
    except Exception:
        return None
    return None


def _fetch_query(query: str, tag: str, start: date, end: date,
                 sleep: float = 1.0) -> pd.DataFrame:
    """Fetch Google News RSS for one query over monthly chunks with caching."""
    NEWS_CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    cur = date(start.year, start.month, 1)
    end_limit = end + timedelta(days=1)
    while cur < end_limit:
        nxt = date(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1)
        chunk_end = min(nxt, end_limit)
        key = f"{tag}_{cur.isoformat()}_{chunk_end.isoformat()}"
        cache_path = NEWS_CACHE / f"{key}.csv"
        if cache_path.exists():
            df = pd.read_csv(cache_path)
            frames.append(df)
            cur = nxt
            continue
        q = f"{query} after:{cur.isoformat()} before:{chunk_end.isoformat()}"
        text = _get(_google_rss_url(q))
        rows = _parse_rss(text, source_hint="Google News") if text else []
        # keep only items inside the requested window (Google occasionally
        # ignores the date operators at boundaries)
        clean = []
        for row in rows:
            ts = row.get("published")
            if pd.isna(ts):
                continue
            d = ts.tz_convert(None).normalize() if getattr(ts, "tz", None) is not None else ts.normalize()
            if cur <= d.date() < chunk_end:
                clean.append({
                    "date": d,
                    "title": row["title"],
                    "source": row["source"],
                    "link": row["link"],
                    "published": ts,
                    "query_tag": tag,
                })
        df = pd.DataFrame(clean)
        if not df.empty:
            df.to_csv(cache_path, index=False)
        else:
            # cache empty results as an empty frame with columns
            pd.DataFrame(columns=["date", "title", "source", "link", "published", "query_tag"]).to_csv(cache_path, index=False)
        frames.append(df)
        time.sleep(sleep)
        cur = nxt
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_historical_news(start: str = "2012-01-01", end: str | None = None,
                          refresh: bool = False, sleep: float = 1.0) -> pd.DataFrame:
    """Fetch and score historical Nifty/Sensex headlines from Google News RSS."""
    IMPROVED_DIR.mkdir(parents=True, exist_ok=True)
    if HEADLINES_PATH.exists() and not refresh:
        return pd.read_csv(HEADLINES_PATH, parse_dates=["date"])
    start_d = pd.Timestamp(start).date()
    end_d = pd.Timestamp(end).date() if end else (pd.Timestamp.today().date() + timedelta(days=1))
    frames = []
    for tag, query in HISTORICAL_QUERIES:
        # The second query adds sector/RBI/FII coverage; use it from 2017
        # onwards where Google News archive coverage is dense.
        q_start = date(2017, 1, 1) if tag == "drivers" else start_d
        if q_start > end_d:
            continue
        df = _fetch_query(query, tag, q_start, end_d, sleep=sleep)
        if len(df):
            frames.append(df)
        print(f"  historical news [{tag}] rows={len(df)}", flush=True)
    if not frames:
        return pd.DataFrame()
    items = pd.concat(frames, ignore_index=True)
    items = items.drop_duplicates(subset=["date", "title", "source"]).reset_index(drop=True)
    items["date"] = pd.to_datetime(items["date"]).dt.tz_localize(None).dt.normalize()
    scored = items["title"].map(score_headline)
    items["score"] = [s["score"] for s in scored]
    items["sent_norm"] = [s["sent_norm"] for s in scored]
    items["pos_hits"] = [s["pos_hits"] for s in scored]
    items["neg_hits"] = [s["neg_hits"] for s in scored]
    items["events"] = ["|".join(s["events"]) for s in scored]
    items = items.sort_values(["date", "published"]).reset_index(drop=True)
    items.to_csv(HEADLINES_PATH, index=False)
    print(f"Saved {len(items)} scored headlines to {HEADLINES_PATH.resolve()}", flush=True)
    return items


def fetch_live_news(sleep: float = 0.5) -> pd.DataFrame:
    """Fetch the latest market headlines from Google News and direct RSS feeds."""
    rows: list[dict] = []
    urls: list[tuple[str, str]] = [(_google_rss_url(q), "Google News") for q in LIVE_QUERIES]
    urls += [(url, name) for name, url in DIRECT_FEEDS.items()]
    seen = set()
    for url, source in urls:
        text = _get(url)
        if not text:
            continue
        for row in _parse_rss(text, source_hint=source):
            title = row["title"].strip()
            if not title or title in seen:
                continue
            # filter to India-market relevance for direct feeds
            tl = (title + " " + row.get("description", "")).lower()
            if source != "Google News" and not any(
                k in tl for k in ["nifty", "sensex", "market", "stock", "rbi", "rupee",
                                  "fii", "dii", "bank", "it ", "earnings", "index", "bse", "nse"]
            ):
                continue
            seen.add(title)
            ts = row.get("published")
            if pd.isna(ts):
                ts = pd.Timestamp.utcnow()
            ts = ts.tz_convert(None) if getattr(ts, "tz", None) is not None else ts
            score = score_headline(title)
            rows.append({
                "published": ts,
                "date": ts.normalize(),
                "title": title,
                "source": row["source"] or source,
                "link": row["link"],
                "query_tag": "live",
                "score": score["score"],
                "sent_norm": score["sent_norm"],
                "pos_hits": score["pos_hits"],
                "neg_hits": score["neg_hits"],
                "events": "|".join(score["events"]),
            })
        time.sleep(sleep)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("published", ascending=False).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------
# Daily aggregation and impact analysis
# --------------------------------------------------------------------------
def _event_dummies(items: pd.DataFrame) -> pd.DataFrame:
    events = items["events"].fillna("").astype(str)
    out = pd.DataFrame(index=items.index)
    for key in EVENT_KEYS:
        out[f"ev_{key}"] = events.str.contains(rf"(?:^|\|){re.escape(key)}(?:\||$)",
                                                regex=True).astype(float)
    return out


def rescore_headlines(items: pd.DataFrame | None = None) -> pd.DataFrame:
    """Re-apply the current lexicon to cached headlines and save."""
    if items is None:
        items = pd.read_csv(HEADLINES_PATH, parse_dates=["date"])
    items = items.copy()
    scored = items["title"].fillna("").map(score_headline)
    items["score"] = [s["score"] for s in scored]
    items["sent_norm"] = [s["sent_norm"] for s in scored]
    items["pos_hits"] = [s["pos_hits"] for s in scored]
    items["neg_hits"] = [s["neg_hits"] for s in scored]
    items["events"] = ["|".join(s["events"]) for s in scored]
    items.to_csv(HEADLINES_PATH, index=False)
    return items


def build_daily_news_features(items: pd.DataFrame | None = None,
                              save: bool = True) -> pd.DataFrame:
    """Aggregate scored headlines into a daily feature table."""
    if items is None:
        if not HEADLINES_PATH.exists():
            return pd.DataFrame()
        items = pd.read_csv(HEADLINES_PATH, parse_dates=["date"])
    if items.empty:
        return pd.DataFrame()
    items = items.copy()
    items["date"] = pd.to_datetime(items["date"]).dt.normalize()
    items["sent_norm"] = pd.to_numeric(items["sent_norm"], errors="coerce").fillna(0.0)
    items["score"] = pd.to_numeric(items["score"], errors="coerce").fillna(0.0)
    ev = _event_dummies(items)
    tmp = pd.concat([items[["date", "sent_norm", "score", "pos_hits", "neg_hits"]], ev], axis=1)

    grouped = tmp.groupby("date")
    daily = pd.DataFrame({
        "news_count": grouped.size(),
        "news_sent": grouped["sent_norm"].mean(),
        "news_score_sum": grouped["score"].sum(),
        "news_pos_hits": grouped["pos_hits"].sum(),
        "news_neg_hits": grouped["neg_hits"].sum(),
    })
    ev_cols = [c for c in ev.columns if c.startswith("ev_")]
    if ev_cols:
        ev_daily = grouped[ev_cols].sum()
        ev_daily = ev_daily.div(daily["news_count"].replace(0, np.nan), axis=0)
        daily = daily.join(ev_daily)

    # Fill non-trading dates so the series is continuous for rolling windows
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx)
    daily["news_count"] = daily["news_count"].fillna(0.0)
    daily["news_sent"] = daily["news_sent"].fillna(0.0)
    daily["news_score_sum"] = daily["news_score_sum"].fillna(0.0)
    daily["news_pos_hits"] = daily["news_pos_hits"].fillna(0.0)
    daily["news_neg_hits"] = daily["news_neg_hits"].fillna(0.0)
    for c in ev_cols:
        daily[c] = daily[c].fillna(0.0)

    # Derived momentum / attention features on the calendar series
    daily["news_sent_3d"] = daily["news_sent"].rolling(3, min_periods=1).mean()
    daily["news_sent_5d"] = daily["news_sent"].rolling(5, min_periods=1).mean()
    daily["news_sent_21d"] = daily["news_sent"].rolling(21, min_periods=1).mean()
    daily["news_sent_chg5"] = daily["news_sent_5d"] - daily["news_sent_21d"]
    count_base = daily["news_count"].rolling(21, min_periods=5).mean().shift(1)
    daily["news_count_rel"] = daily["news_count"] / (count_base.fillna(daily["news_count"].mean()) + 1e-6)
    total_hits = daily["news_pos_hits"] + daily["news_neg_hits"] + 1.0
    daily["news_pos_ratio"] = daily["news_pos_hits"] / total_hits
    daily["news_neg_ratio"] = daily["news_neg_hits"] / total_hits
    daily["news_net_hits"] = (daily["news_pos_hits"] - daily["news_neg_hits"]) / total_hits
    daily.index.name = "date"
    if save:
        IMPROVED_DIR.mkdir(parents=True, exist_ok=True)
        daily.to_csv(NEWS_DAILY_PATH)
    return daily


def align_news_to_trading_days(news_daily: pd.DataFrame,
                               trading_index: pd.DatetimeIndex,
                               lag_days: int = 1) -> pd.DataFrame:
    """Align daily news features to a trading calendar.

    ``lag_days=1`` shifts features by one trading day so a forecast at the
    close of day D only uses news available before day D (no lookahead from
    after-close articles).  Forward-fills weekends/holidays.
    """
    if news_daily is None or news_daily.empty:
        return pd.DataFrame(index=trading_index)
    full = news_daily.reindex(news_daily.index.union(trading_index)).sort_index().ffill()
    aligned = full.reindex(trading_index)
    if lag_days:
        aligned = aligned.shift(lag_days)
    return aligned


def analyze_news_impact(nifty_close: pd.Series,
                        news_daily: pd.DataFrame | None = None,
                        save: bool = True) -> pd.DataFrame:
    """Measure the relationship between news features and forward Nifty returns.

    Uses lag-1 news features (causal at the close) and computes Pearson and
    Spearman rank correlation plus tercile spread for 1d/5d/21d/63d returns.
    """
    if news_daily is None:
        if not NEWS_DAILY_PATH.exists():
            return pd.DataFrame()
        news_daily = pd.read_csv(NEWS_DAILY_PATH, index_col=0, parse_dates=True)
    aligned = align_news_to_trading_days(news_daily, nifty_close.index, lag_days=1)
    ret = nifty_close.pct_change()
    feats = ["news_sent", "news_sent_3d", "news_sent_5d", "news_sent_chg5",
             "news_count_rel", "news_net_hits", "news_pos_ratio"]
    feats += [c for c in aligned.columns if c.startswith("ev_")][:8]
    feats = [f for f in feats if f in aligned.columns]

    rows = []
    for h in [1, 5, 21, 63]:
        fwd = nifty_close.shift(-h) / nifty_close - 1.0
        for f in feats:
            x = aligned[f].astype(float)
            pair = pd.concat([x, fwd], axis=1).dropna()
            if len(pair) < 100 or pair[f].nunique() < 5:
                continue
            ic = pair[f].corr(pair.iloc[:, 1])
            # Spearman rank correlation without requiring scipy
            rank_ic = pair[f].rank().corr(pair.iloc[:, 1].rank())
            # tercile spread
            try:
                bins = pd.qcut(pair[f], 3, labels=["low", "mid", "high"], duplicates="drop")
                means = pair.iloc[:, 1].groupby(bins, observed=True).mean()
                spread = float(means.get("high", np.nan) - means.get("low", np.nan))
            except Exception:
                spread = np.nan
            rows.append({
                "horizon_days": h, "feature": f, "n": len(pair),
                "pearson_ic": ic, "rank_ic": rank_ic,
                "high_minus_low_mean_ret": spread,
            })
    impact = pd.DataFrame(rows)
    if save and len(impact):
        IMPROVED_DIR.mkdir(parents=True, exist_ok=True)
        impact.to_csv(NEWS_IMPACT_PATH, index=False)
    return impact
