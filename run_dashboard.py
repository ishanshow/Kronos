"""Launch the Kronos Nifty Intelligence dashboard.

Usage:
    python run_dashboard.py [--port 5055] [--host 127.0.0.1]
    python run_dashboard.py --rebuild   # rebuild static/data.json first
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5055)
    p.add_argument("--rebuild", action="store_true", help="rebuild the dashboard dataset before serving")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    if args.rebuild:
        print("Rebuilding dashboard dataset...")
        subprocess.run([sys.executable, "-m", "nifty_dashboard.build_data"], cwd=str(ROOT), check=True)

    from nifty_dashboard.app import app
    print(f"\n  Kronos Nifty Intelligence  ->  http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
