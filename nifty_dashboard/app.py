"""Flask app for the Kronos Nifty Intelligence dashboard.

Run from repository root:
    python -m nifty_dashboard.app
    # or
    python run_dashboard.py

API:
    GET  /api/data           dashboard JSON snapshot
    GET  /api/status         data freshness + current/last job
    POST /api/jobs           start background job {"mode": "rebuild" | "refetch"}
    GET  /api/jobs/current   current/latest job status + log
    GET  /api/jobs/<id>      specific job status
    POST /api/refresh        backward-compatible alias for mode=rebuild or body.mode
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
STATIC_DIR = BASE_DIR / "static"
DATA_PATH = STATIC_DIR / "data.json"
IMPROVED_DIR = ROOT_DIR / "nifty_analysis" / "improved"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"),
            static_folder=str(STATIC_DIR), static_url_path="/static")

# ---------------------------------------------------------------------------
# background job manager
# ---------------------------------------------------------------------------
JOBS: dict[str, dict] = {}
JOB_ORDER: list[str] = []
CURRENT_JOB_ID: str | None = None
JOBS_LOCK = threading.Lock()
MAX_LOG_LINES = 500
ALLOWED_SOURCES = {
    "nifty", "sectors", "macro", "breadth", "options", "participant",
    "flows", "news", "llmnews", "stocks", "alt", "stockfc", "stockagg",
    "forecast21", "forecast30", "forecast63",
}


def _now_str() -> str:
    return datetime.now().strftime("%d/%m/%Y %H:%M:%S")


def _fmt_dmy(value, with_time: bool = False) -> str | None:
    """Format a date/datetime as DD/MM/YYYY (optionally HH:MM)."""
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        return ts.strftime("%d/%m/%Y %H:%M" if with_time else "%d/%m/%Y")
    except Exception:
        return None


def _job_public(job: dict | None) -> dict | None:
    if job is None:
        return None
    out = dict(job)
    out["logs"] = job.get("logs", [])[-120:]
    return out


def _run_job(job_id: str, mode: str, source: str | None = None):
    global CURRENT_JOB_ID
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT_DIR) + (os.pathsep + existing if existing else "")
    cmd = [sys.executable, "-m", "nifty_dashboard.refresh_job", "--mode", mode]
    if source:
        cmd += ["--source", source]
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT_DIR), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            bufsize=1,
        )
        with JOBS_LOCK:
            JOBS[job_id]["pid"] = proc.pid
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            with JOBS_LOCK:
                job = JOBS[job_id]
                if line.startswith("STEP|"):
                    parts = line.split("|", 3)
                    if len(parts) == 4:
                        try:
                            cur = int(parts[1]); total = int(parts[2])
                            job["step_index"] = cur
                            job["total_steps"] = total
                            job["step_label"] = parts[3]
                            job["progress"] = round(((cur - 1) / max(total, 1)) * 100, 1)
                            job["logs"].append(f"▶ Step {cur}/{total}: {parts[3]}")
                        except Exception:
                            job["logs"].append(line)
                    else:
                        job["logs"].append(line)
                else:
                    job["logs"].append(line)
                if len(job["logs"]) > MAX_LOG_LINES:
                    job["logs"] = job["logs"][-MAX_LOG_LINES:]
        rc = proc.wait()
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["finished_at"] = _now_str()
            job["duration_s"] = round(time.time() - job["started_ts"], 1)
            if rc == 0:
                job["status"] = "success"
                job["progress"] = 100.0
                job["step_label"] = "Completed"
                job["error"] = None
            else:
                job["status"] = "error"
                job["error"] = f"Worker exited with code {rc}"
    except Exception as exc:  # pragma: no cover
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "error"
            job["error"] = str(exc)
            job["finished_at"] = _now_str()
            job["duration_s"] = round(time.time() - job["started_ts"], 1)
            job["logs"].append(f"ERROR: {exc}")
    finally:
        with JOBS_LOCK:
            CURRENT_JOB_ID = None


def _start_job(mode: str, source: str | None = None) -> tuple[dict, int]:
    global CURRENT_JOB_ID
    if mode not in ("rebuild", "refetch", "source"):
        return {"error": f"Unknown mode {mode!r}; use 'rebuild', 'refetch' or 'source'"}, 400
    if mode == "source":
        if not source or source not in ALLOWED_SOURCES:
            return {"error": f"Unknown or missing source {source!r}; choose one of {sorted(ALLOWED_SOURCES)}"}, 400
    else:
        source = None
    with JOBS_LOCK:
        if CURRENT_JOB_ID is not None and JOBS.get(CURRENT_JOB_ID, {}).get("status") == "running":
            return {"error": "A job is already running", "job": _job_public(JOBS[CURRENT_JOB_ID])}, 409
        job_id = uuid.uuid4().hex[:10]
        job = {
            "id": job_id, "mode": mode, "source": source, "status": "running",
            "started_at": _now_str(), "started_ts": time.time(),
            "finished_at": None, "duration_s": None,
            "progress": 0.0, "step_index": 0, "total_steps": 2 if mode in ("refetch", "source") else 1,
            "step_label": "Starting…", "logs": [], "error": None,
        }
        JOBS[job_id] = job
        JOB_ORDER.append(job_id)
        CURRENT_JOB_ID = job_id
        # trim old jobs
        while len(JOB_ORDER) > 20:
            old = JOB_ORDER.pop(0)
            JOBS.pop(old, None)
        thread = threading.Thread(target=_run_job, args=(job_id, mode, source), daemon=True)
        thread.start()
        return _job_public(job), 202


# ---------------------------------------------------------------------------
# freshness / status helpers
# ---------------------------------------------------------------------------
def _fmt_mtime(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return None


def _csv_last_date(path: Path, col: str | None = None) -> str | None:
    try:
        if col:
            df = pd.read_csv(path, usecols=[col])
            s = pd.to_datetime(df[col], errors="coerce").dropna()
        else:
            df = pd.read_csv(path, usecols=[0])
            s = pd.to_datetime(df.iloc[:, 0], errors="coerce").dropna()
        if len(s) == 0:
            return None
        return s.max().strftime("%Y-%m-%d")
    except Exception:
        return None


def _forecast_origin_date(path: Path) -> str | None:
    """Origin date of a forecast CSV = previous business day before first forecast bar."""
    try:
        df = pd.read_csv(path, usecols=["date"])
        s = pd.to_datetime(df["date"], errors="coerce").dropna()
        if len(s) == 0:
            return None
        first = s.min().normalize()
        prev = pd.bdate_range(end=first, periods=2)
        origin = prev[0] if len(prev) >= 2 else first
        return origin.strftime("%Y-%m-%d")
    except Exception:
        return None


def _business_days_after(latest: str | None, today) -> int:
    """Number of weekdays strictly after latest date up to today."""
    if not latest:
        return 0
    try:
        d = pd.Timestamp(latest).date()
        if d >= today:
            return 0
        return int(len(pd.bdate_range(start=d + pd.Timedelta(days=1), end=today)))
    except Exception:
        return 0


def _build_status() -> dict:
    meta = {}
    if DATA_PATH.exists():
        try:
            meta = json.loads(DATA_PATH.read_text(encoding="utf-8")).get("meta", {})
        except Exception:
            meta = {}
    sources = []
    today = datetime.now().date()

    def add(sid, name, latest, path: Path, note="", allowed_lag=0):
        exists = path.exists()
        updated = _fmt_mtime(path) if exists else None
        latest_dt = pd.Timestamp(latest).date() if latest else None
        if latest_dt is not None:
            days_ago = max(0, int((today - latest_dt).days))
            bus_days_ago = _business_days_after(latest, today)
        else:
            days_ago = None
            bus_days_ago = None
        sources.append({
            "id": sid, "name": name, "latest": latest,
            "latest_display": _fmt_dmy(latest),
            "updated": updated,
            "updated_display": _fmt_dmy(updated, with_time=True),
            "exists": exists, "note": note,
            "days_ago": days_ago, "business_days_ago": bus_days_ago,
            "allowed_lag": allowed_lag,
        })

    p = IMPROVED_DIR / "nifty_daily_extended.csv"
    add("nifty", "Nifty 50 daily prices", _csv_last_date(p), p)
    nifty_latest = sources[-1]["latest"]
    p = IMPROVED_DIR / "sector_ohlcv" / "banknifty.csv"
    add("sectors", "Sector indices", _csv_last_date(p), p)
    p = IMPROVED_DIR / "macro_closes.csv"
    add("macro", "Macro / cross-asset", _csv_last_date(p), p)
    p = IMPROVED_DIR / "breadth_features.csv"
    add("breadth", "Breadth & constituents", _csv_last_date(p), p)
    p = IMPROVED_DIR / "derivatives_features.csv"
    add("options", "Options / F&O bhavcopy", _csv_last_date(p), p)
    p = IMPROVED_DIR / "participant_oi_features.csv"
    add("participant", "Participant-wise OI", _csv_last_date(p), p)
    p = IMPROVED_DIR / "flow_features.csv"
    add("flows", "FPI / FII-DII flows", _csv_last_date(p), p, allowed_lag=1)
    p = IMPROVED_DIR / "news_daily.csv"
    add("news", "News headlines & sentiment", _csv_last_date(p), p, allowed_lag=1)
    p = IMPROVED_DIR / "news_llm_daily.csv"
    add("llmnews", "LLM news sentiment (OpenCode Go)", _csv_last_date(p), p, allowed_lag=1,
        note="daily features")
    p = IMPROVED_DIR / "constituents_ohlcv" / "close.csv"
    add("stocks", "Nifty 50 constituents (OHLCV & weights)", _csv_last_date(p), p)
    p = IMPROVED_DIR / "alt_features.csv"
    add("alt", "Phase-3 alt data (global/ETF/F&O/options)", _csv_last_date(p), p)
    p = IMPROVED_DIR / "live" / "stock_forecasts_21d.csv"
    add("stockfc", "Stock-level Kronos forecasts (live)", _csv_last_date(p, "origin_date"), p,
        note="forecast origin")
    p = IMPROVED_DIR / "stock_aggregate_features.csv"
    add("stockagg", "Stock aggregation features", _csv_last_date(p, "origin_date"), p,
        note="aggregate origin")
    p = IMPROVED_DIR / "v2" / "live" / "v2_forecast_21d.csv"
    add("forecast21", "V2 21d forecast", _forecast_origin_date(p), p, note="forecast origin")
    p = IMPROVED_DIR / "v2" / "live" / "v2_forecast_dec_jan.csv"
    add("forecast30", "V2 30d forecast", _forecast_origin_date(p), p, note="forecast origin")
    p = IMPROVED_DIR / "live" / "forecast_63d.csv"
    add("forecast63", "63d forecast base path", _forecast_origin_date(p), p, note="forecast origin")

    # compute lag vs Nifty + age status/colour class
    for s in sources:
        latest = s["latest"]
        lag_bus = _business_days_after(latest, pd.Timestamp(nifty_latest).date()) if latest and nifty_latest else 0
        # note: _business_days_after returns weekdays after `latest` up to nifty date
        s["lag_business_days"] = lag_bus if (latest and nifty_latest and pd.Timestamp(latest).date() < pd.Timestamp(nifty_latest).date()) else 0
        if not s["exists"] or latest is None:
            s["status"] = "missing"
            s["status_label"] = "Missing"
        else:
            behind = s["lag_business_days"] > s.get("allowed_lag", 0)
            age = s["days_ago"] if s["days_ago"] is not None else 999
            if age <= 1 and not behind:
                s["status"] = "fresh"; s["status_label"] = "Fresh"
            elif age <= 3 and not behind:
                s["status"] = "aging"; s["status_label"] = "Aging"
            else:
                s["status"] = "stale"; s["status_label"] = "Stale" + (" · behind Nifty" if behind else "")

    with JOBS_LOCK:
        cur = JOBS.get(CURRENT_JOB_ID) if CURRENT_JOB_ID else None
        last = JOBS[JOB_ORDER[-1]] if JOB_ORDER else None
        job = _job_public(cur or last)
    return {
        "data_meta": meta,
        "sources": sources,
        "job": job,
        "running": bool(cur and cur.get("status") == "running"),
        "server_time": _now_str(),
        "server_date_display": today.strftime("%d/%m/%Y"),
        "nifty_latest": nifty_latest,
        "nifty_latest_display": _fmt_dmy(nifty_latest),
    }


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    if not DATA_PATH.exists():
        return jsonify({"error": "data.json missing. Run: python -m nifty_dashboard.build_data"}), 503
    resp = app.response_class(DATA_PATH.read_text(encoding="utf-8"), mimetype="application/json")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/status")
def api_status():
    return jsonify(_build_status())


@app.route("/api/jobs", methods=["POST"])
def api_start_job():
    body = request.get_json(silent=True) or {}
    mode = str(body.get("mode", "rebuild")).lower()
    source = body.get("source")
    source = str(source).lower() if source is not None else None
    payload, code = _start_job(mode, source)
    return jsonify(payload), code


@app.route("/api/jobs/current")
def api_job_current():
    with JOBS_LOCK:
        job = JOBS.get(CURRENT_JOB_ID) if CURRENT_JOB_ID else (JOBS[JOB_ORDER[-1]] if JOB_ORDER else None)
        payload = _job_public(job)
        running = bool(job and job.get("status") == "running")
    return jsonify({"job": payload, "running": running})


@app.route("/api/jobs/<job_id>")
def api_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        return jsonify(_job_public(job))


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Backward-compatible alias; body {"mode": "rebuild"|"refetch"|"source", "source": "..."}."""
    body = request.get_json(silent=True) or {}
    mode = str(body.get("mode", "rebuild")).lower()
    source = body.get("source")
    source = str(source).lower() if source is not None else None
    payload, code = _start_job(mode, source)
    return jsonify(payload), code


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(str(STATIC_DIR), "favicon.svg", mimetype="image/svg+xml")


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5055)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    print(f"Dashboard: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
