"""Data enrichment and modeling improvements for Kronos on Indian indices.

Modules:
    data      - market/sector/macro data download and caching (incl. volume fix)
    news      - historical and live news fetching + finance sentiment scoring
    features  - technical, cross-asset, sector and news features
    modeling  - enhanced Kronos inference, overlays, walk-forward ridge stack
"""

from pathlib import Path

ANALYSIS_DIR = Path("nifty_analysis")
IMPROVED_DIR = ANALYSIS_DIR / "improved"
