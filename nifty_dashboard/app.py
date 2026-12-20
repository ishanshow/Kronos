"""Flask app for the Kronos Nifty Intelligence dashboard.

Run from repository root:
    python -m nifty_dashboard.app
    # or
    python run_dashboard.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_PATH = STATIC_DIR / "data.json"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"),
            static_folder=str(STATIC_DIR), static_url_path="/static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    if not DATA_PATH.exists():
        return jsonify({"error": "data.json missing. Run: python -m nifty_dashboard.build_data"}), 503
    return app.response_class(DATA_PATH.read_text(encoding="utf-8"), mimetype="application/json")


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Rebuild dashboard data from the underlying cached model/data artifacts."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "nifty_dashboard.build_data"],
            cwd=str(BASE_DIR.parent), capture_output=True, text=True, timeout=480,
        )
        if proc.returncode != 0:
            return jsonify({"ok": False, "error": (proc.stderr or proc.stdout)[-800:]}), 500
        return jsonify({"ok": True, "output": proc.stdout[-400:]})
    except Exception as exc:  # pragma: no cover
        return jsonify({"ok": False, "error": str(exc)}), 500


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
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
