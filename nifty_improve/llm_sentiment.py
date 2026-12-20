"""LLM-scored news sentiment via OpenCode Go / local OpenCode service.

Scores each headline independently with a point-in-time instruction so the
backtest can apply a strict retroactive cutoff: a forecast at origin T only
uses scores of headlines published before T (daily features are lagged one
trading day exactly like the lexicon features).

The scorer uses the locally authenticated OpenCode service (``opencode api``
/ service.json) so an OpenCode Go subscription stored in OpenCode works
without copying API keys into the repository.  If ``OPENCODE_GO_API_KEY`` is
provided, the direct OpenAI-compatible OpenCode Go endpoint is used instead.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import IMPROVED_DIR

HEADLINES_PATH = IMPROVED_DIR / "news_headlines.csv"
LLM_SCORES_PATH = IMPROVED_DIR / "news_llm_scores.csv"
LLM_DAILY_PATH = IMPROVED_DIR / "news_llm_daily.csv"
LLM_TAGS_PATH = IMPROVED_DIR / "news_llm_live.json"

DEFAULT_MODEL = "claude-haiku-5-5"
GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"

LLM_FEATURES = [
    "llm_sent", "llm_sent_w", "llm_conf", "llm_sent_3d", "llm_sent_5d",
    "llm_sent_21d", "llm_sent_chg5", "llm_count", "llm_abs_sent",
    "llm_pos_ratio", "llm_neg_ratio", "llm_net_pos",
    "llm_sent_w_3d", "llm_sent_w_5d", "llm_sent_w_chg5",
    "llm_rel_count", "llm_rel_sent", "llm_rel_sent_3d", "llm_rel_sent_5d",
    "llm_rel_sent_chg5", "llm_highconf_share",
]

SYSTEM_PROMPT = """You are a point-in-time financial news sentiment classifier for Indian equity markets (Nifty 50).
For each headline, assign:
1. score: expected immediate (1-5 trading day) directional impact on Indian equities, from -1.0 (strongly bearish) to +1.0 (strongly bullish), 0 for neutral/ambiguous.
2. confidence: 0.0-1.0, how clear the directional implication is.
Rules:
- Judge ONLY the information in the headline as published. Do NOT use or recall what happened later, and do not use knowledge of subsequent market moves.
- Interpret from an Indian equity investor's perspective: RBI/Fed policy, inflation, rupee, crude, FII/DII flows, earnings, growth, tariffs/geopolitics, regulation, index direction.
- Positive words can be bearish if they imply tighter policy/higher inflation/higher oil; negative words can be bullish if they imply rate cuts/stimulus/cooling inflation.
- Pure listicles, "stocks to watch", price-target repeats without direction, or ambiguous headlines should get score ~0 and low confidence.
- Scores should be calibrated and comparable across headlines; use the full [-1, 1] range sparingly for strong, material news.
Return ONLY valid JSON: an object mapping each numeric id (as a string) to [score, confidence].
Example: {"0": [0.6, 0.8], "1": [-0.7, 0.85], "2": [0.0, 0.2]}
No markdown, no explanation, no extra keys."""


def headline_id(date, title, source) -> str:
    raw = f"{pd.Timestamp(date).strftime('%Y-%m-%d')}|{title}|{source}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def load_headlines() -> pd.DataFrame:
    h = pd.read_csv(HEADLINES_PATH, parse_dates=["date"])
    h["date"] = pd.to_datetime(h["date"]).dt.tz_localize(None).dt.normalize()
    return h


# ---------------------------------------------------------------------------
# Service discovery / API clients
# ---------------------------------------------------------------------------
def _service_password() -> str:
    p = Path.home() / ".config" / "opencode" / "service.json"
    if not p.exists():
        p = Path.home() / ".local" / "share" / "opencode" / "service.json"
    return json.loads(p.read_text(encoding="utf-8"))["password"]


def _discover_server() -> str:
    env_url = os.environ.get("OPENCODE_SERVER_URL")
    if env_url:
        return env_url.rstrip("/")
    try:
        proc = subprocess.run(["opencode", "api", "get", "/api/info"],
                              capture_output=True, text=True, timeout=15, shell=True)
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            info = json.loads(proc.stdout.strip())
            urls = info.get("urls") or []
            if urls:
                return urls[0].rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:28894"


class LocalOpenCodeClient:
    """Thin client for the local OpenCode service (/api/session/.../generate)."""

    def __init__(self):
        self.base = _discover_server()
        pw = _service_password()
        token = base64.b64encode(("opencode:" + pw).encode()).decode()
        self.headers = {"Authorization": "Basic " + token}

    def score_batch(self, titles: list[str], model: str = DEFAULT_MODEL,
                    timeout: int = 120) -> dict[int, tuple[float, float]]:
        payload = "\n".join(f"{i}: {str(t).replace(chr(10), ' ').strip()}" for i, t in enumerate(titles))
        prompt = SYSTEM_PROMPT + "\n\nHeadlines:\n" + payload
        r = requests.post(self.base + "/api/session", headers=self.headers, json={
            "title": "Nifty news sentiment batch",
            "model": {"providerID": "opencode-go", "id": model},
            "location": {"directory": str(Path(__file__).resolve().parent.parent)},
        }, timeout=30)
        r.raise_for_status()
        sid = r.json()["data"]["id"]
        try:
            r2 = requests.post(self.base + f"/api/session/{sid}/generate",
                               headers=self.headers, json={"prompt": prompt}, timeout=timeout)
            r2.raise_for_status()
            text = (r2.json().get("data") or {}).get("text", "") or ""
        finally:
            try:
                requests.delete(self.base + f"/api/session/{sid}", headers=self.headers, timeout=10)
            except Exception:
                pass
        return _parse_scores(text, len(titles))


class DirectGoClient:
    """Direct OpenCode Go OpenAI-compatible client using OPENCODE_GO_API_KEY."""

    def __init__(self, api_key: str | None = None):
        self.key = api_key or os.environ.get("OPENCODE_GO_API_KEY", "")
        if not self.key:
            raise RuntimeError("OPENCODE_GO_API_KEY is not set")
        self.base = GO_BASE_URL

    def score_batch(self, titles: list[str], model: str = DEFAULT_MODEL,
                    timeout: int = 120) -> dict[int, tuple[float, float]]:
        payload = "\n".join(f"{i}: {str(t).replace(chr(10), ' ').strip()}" for i, t in enumerate(titles))
        r = requests.post(self.base + "/chat/completions", headers={
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
        }, json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Headlines:\n" + payload},
            ],
            "temperature": 0,
        }, timeout=timeout)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return _parse_scores(text, len(titles))


def _parse_scores(text: str, n: int) -> dict[int, tuple[float, float]]:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0 or j <= i:
        raise ValueError(f"no JSON object in response: {text[:160]!r}")
    obj = json.loads(t[i:j + 1])
    out = {}
    for k, v in obj.items():
        try:
            idx = int(k)
        except Exception:
            continue
        if not (0 <= idx < n):
            continue
        if isinstance(v, (list, tuple)) and len(v) >= 1:
            s = float(np.clip(float(v[0]), -1.0, 1.0))
            c = float(np.clip(float(v[1]), 0.0, 1.0)) if len(v) > 1 else 0.5
        elif isinstance(v, dict):
            s = float(np.clip(float(v.get("score", v.get("sentiment", 0.0))), -1.0, 1.0))
            c = float(np.clip(float(v.get("confidence", 0.5)), 0.0, 1.0))
        else:
            continue
        out[idx] = (s, c)
    return out


def _client():
    if os.environ.get("OPENCODE_GO_API_KEY"):
        return DirectGoClient()
    return LocalOpenCodeClient()


def score_batch_robust(client, titles: list[str], model: str,
                       max_retries: int = 3) -> list[tuple[float, float] | None]:
    """Score a batch, retrying and splitting on malformed/missing responses."""
    for attempt in range(max_retries):
        try:
            parsed = client.score_batch(titles, model=model)
            if len(parsed) == len(titles):
                return [parsed[i] for i in range(len(titles))]
            # partial result: keep what we have and retry only missing ids
            if len(parsed) >= max(1, int(0.8 * len(titles))):
                missing = [i for i in range(len(titles)) if i not in parsed]
                sub = score_batch_robust(client, [titles[i] for i in missing], model,
                                         max_retries=max_retries)
                for k, i in enumerate(missing):
                    parsed[i] = sub[k] if sub and sub[k] is not None else (0.0, 0.0)
                return [parsed[i] for i in range(len(titles))]
        except Exception as exc:
            if attempt == max_retries - 1:
                print(f"  batch retries exhausted: {str(exc)[:120]}", flush=True)
        time.sleep(0.8 * (attempt + 1))
    if len(titles) > 1:
        mid = len(titles) // 2
        left = score_batch_robust(client, titles[:mid], model, max_retries=2)
        right = score_batch_robust(client, titles[mid:], model, max_retries=2)
        return left + right
    return [(0.0, 0.0)]


def score_headlines(headlines: pd.DataFrame | None = None, model: str = DEFAULT_MODEL,
                    batch_size: int = 60, workers: int = 4, limit: int = 0,
                    cache_path: Path = LLM_SCORES_PATH, force: bool = False) -> pd.DataFrame:
    """Score missing headlines and cache results; safe to resume."""
    if headlines is None:
        headlines = load_headlines()
    h = headlines.copy().reset_index(drop=True)
    h["date"] = pd.to_datetime(h["date"]).dt.tz_localize(None).dt.normalize()
    h["hid"] = [headline_id(d, t, s) for d, t, s in zip(h["date"], h["title"], h["source"])]
    cached = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(
        columns=["hid", "llm_sent", "llm_conf", "llm_model"])
    done = set(cached["hid"].astype(str))
    todo = h[~h["hid"].isin(done)].drop_duplicates("hid").reset_index(drop=True)
    if force:
        cached = cached.iloc[0:0]
        todo = h.drop_duplicates("hid").reset_index(drop=True)
    if limit:
        todo = todo.head(limit)
    print(f"[llm-sent] cached={len(done)} pending={len(todo)} model={model} batch={batch_size} workers={workers}",
          flush=True)
    if todo.empty:
        return cached

    batches = [todo.iloc[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    lock = threading.Lock()
    t0 = time.time()
    n_done = 0
    score_rows: list[dict] = []

    def flush_cache():
        if not score_rows:
            return
        add = pd.DataFrame(score_rows)
        base = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(
            columns=["hid", "llm_sent", "llm_conf", "llm_model"])
        out = pd.concat([base, add], ignore_index=True).drop_duplicates("hid", keep="last")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache_path, index=False)
        score_rows.clear()

    def work(batch_df):
        client = _client()
        titles = batch_df["title"].astype(str).tolist()
        return batch_df["hid"].tolist(), score_batch_robust(client, titles, model)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, b) for b in batches]
        for fut in as_completed(futs):
            try:
                hids, scores = fut.result()
            except Exception as exc:
                print(f"  batch failed: {str(exc)[:120]}", flush=True)
                continue
            with lock:
                for hid, sc in zip(hids, scores):
                    if sc is None:
                        continue
                    score_rows.append({"hid": hid, "llm_sent": sc[0],
                                       "llm_conf": sc[1], "llm_model": model})
                n_done += len(hids)
                if len(score_rows) >= 400 or n_done >= len(todo):
                    flush_cache()
                if n_done % 1000 < batch_size or n_done == len(todo):
                    el = time.time() - t0
                    rate = n_done / max(el, 1e-6)
                    eta = (len(todo) - n_done) / max(rate, 1e-6)
                    print(f"  [{n_done}/{len(todo)}] {el:.0f}s elapsed, eta {eta:.0f}s", flush=True)
    with lock:
        flush_cache()
    return pd.read_csv(cache_path)


def merge_scores(headlines: pd.DataFrame | None = None,
                 cache_path: Path = LLM_SCORES_PATH) -> pd.DataFrame:
    """Merge cached LLM scores back onto every headline (sorted by date)."""
    if headlines is None:
        headlines = load_headlines()
    h = headlines.copy().reset_index(drop=True)
    h["date"] = pd.to_datetime(h["date"]).dt.tz_localize(None).dt.normalize()
    h["hid"] = [headline_id(d, t, s) for d, t, s in zip(h["date"], h["title"], h["source"])]
    sc = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=["hid"])
    sc = sc.drop_duplicates("hid", keep="last")
    out = h.merge(sc[["hid", "llm_sent", "llm_conf", "llm_model"]], on="hid", how="left")
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    return out


def build_daily_llm_features(scored: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    """Daily LLM sentiment features, parallel to build_daily_news_features."""
    if scored is None:
        scored = merge_scores(load_headlines())
    items = scored.dropna(subset=["llm_sent"]).copy()
    if items.empty:
        return pd.DataFrame(columns=LLM_FEATURES)
    items["llm_conf"] = pd.to_numeric(items["llm_conf"], errors="coerce").fillna(0.5)
    items["llm_sent"] = pd.to_numeric(items["llm_sent"], errors="coerce").fillna(0.0)
    items["date"] = pd.to_datetime(items["date"]).dt.normalize()
    items["w"] = items["llm_sent"] * (0.25 + 0.75 * items["llm_conf"])
    items["is_rel"] = (items["llm_conf"] >= 0.25).astype(float)
    items["rel_sent"] = items["llm_sent"] * items["is_rel"]
    groups = items.groupby("date")
    daily = pd.DataFrame({
        "llm_count": groups.size(),
        "llm_sent": groups["llm_sent"].mean(),
        "llm_conf": groups["llm_conf"].mean(),
        "llm_abs_sent": groups["llm_sent"].apply(lambda s: float(s.abs().mean())),
        "llm_pos_ratio": groups["llm_sent"].apply(lambda s: float((s > 0.05).mean())),
        "llm_neg_ratio": groups["llm_sent"].apply(lambda s: float((s < -0.05).mean())),
        "llm_pos_sum": groups["llm_sent"].apply(lambda s: float(s.clip(lower=0).sum())),
        "llm_neg_sum": groups["llm_sent"].apply(lambda s: float((-s.clip(upper=0)).sum())),
        "llm_sent_w_num": groups["w"].sum(),
        "llm_conf_sum": groups["llm_conf"].sum(),
        "llm_rel_count": groups["is_rel"].sum(),
        "llm_rel_sum": groups["rel_sent"].sum(),
        "llm_highconf_share": groups["llm_conf"].apply(lambda s: float((s >= 0.6).mean())),
    })
    daily["llm_net_pos"] = (daily["llm_pos_sum"] - daily["llm_neg_sum"]) / (
        daily["llm_pos_sum"] + daily["llm_neg_sum"] + 0.5)
    daily["llm_sent_w"] = daily["llm_sent_w_num"] / (daily["llm_conf_sum"] + 1e-6)
    daily["llm_rel_sent"] = daily["llm_rel_sum"] / (daily["llm_rel_count"] + 1e-6)
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx)
    for c in ["llm_count", "llm_rel_count"]:
        daily[c] = daily[c].fillna(0.0)
    for c in ["llm_sent", "llm_conf", "llm_abs_sent", "llm_pos_ratio",
              "llm_neg_ratio", "llm_net_pos", "llm_sent_w", "llm_rel_sent",
              "llm_highconf_share"]:
        daily[c] = daily[c].fillna(0.0)
    daily["llm_sent_3d"] = daily["llm_sent"].rolling(3, min_periods=1).mean()
    daily["llm_sent_5d"] = daily["llm_sent"].rolling(5, min_periods=1).mean()
    daily["llm_sent_21d"] = daily["llm_sent"].rolling(21, min_periods=1).mean()
    daily["llm_sent_chg5"] = daily["llm_sent_5d"] - daily["llm_sent_21d"]
    daily["llm_sent_w_3d"] = daily["llm_sent_w"].rolling(3, min_periods=1).mean()
    daily["llm_sent_w_5d"] = daily["llm_sent_w"].rolling(5, min_periods=1).mean()
    daily["llm_sent_w_chg5"] = daily["llm_sent_w_5d"] - daily["llm_sent_w"].rolling(21, min_periods=1).mean()
    daily["llm_rel_sent_3d"] = daily["llm_rel_sent"].rolling(3, min_periods=1).mean()
    daily["llm_rel_sent_5d"] = daily["llm_rel_sent"].rolling(5, min_periods=1).mean()
    daily["llm_rel_sent_chg5"] = daily["llm_rel_sent_5d"] - daily["llm_rel_sent"].rolling(21, min_periods=1).mean()
    daily.index.name = "date"
    out = daily[LLM_FEATURES]
    if save:
        out.to_csv(LLM_DAILY_PATH)
    return out


def score_live_headlines(headlines: pd.DataFrame | None = None,
                         model: str = DEFAULT_MODEL) -> pd.DataFrame:
    """Score recent live headlines and ask for a short reason (for dashboard)."""
    if headlines is None:
        headlines = load_headlines()
    h = headlines.sort_values("date", ascending=False).head(40).copy().reset_index(drop=True)
    h["hid"] = [headline_id(d, t, s) for d, t, s in zip(h["date"], h["title"], h["source"])]
    cached = pd.read_csv(LLM_SCORES_PATH) if LLM_SCORES_PATH.exists() else pd.DataFrame(columns=["hid"])
    out = h.merge(cached.drop_duplicates("hid", keep="last")[["hid", "llm_sent", "llm_conf"]],
                  on="hid", how="left")
    missing = out[out["llm_sent"].isna()]
    if len(missing):
        res = score_headlines(missing[["date", "title", "source"]], model=model,
                              workers=2, batch_size=40)
        out = h.merge(res.drop_duplicates("hid", keep="last")[["hid", "llm_sent", "llm_conf"]],
                      on="hid", how="left")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="score", choices=["score", "daily", "live", "status"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--batch-size", type=int, default=60)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.mode == "score":
        score_headlines(model=args.model, batch_size=args.batch_size,
                        workers=args.workers, limit=args.limit, force=args.force)
        scored = merge_scores()
        daily = build_daily_llm_features(scored)
        print(f"scored headlines={scored['llm_sent'].notna().sum()}/{len(scored)} daily_rows={len(daily)}")
    elif args.mode == "daily":
        scored = merge_scores()
        daily = build_daily_llm_features(scored)
        print(f"daily LLM features: {daily.shape}")
    elif args.mode == "live":
        live = score_live_headlines(model=args.model)
        print(live[["date", "title", "llm_sent", "llm_conf"]].head(10).to_string(index=False))
    else:
        sc = pd.read_csv(LLM_SCORES_PATH) if LLM_SCORES_PATH.exists() else pd.DataFrame()
        print(f"scores={len(sc)} models={sc['llm_model'].value_counts().to_dict() if len(sc) else {}}")


if __name__ == "__main__":
    main()
