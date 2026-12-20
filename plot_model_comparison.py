"""Plot Kronos-small vs Kronos-base forecasts against actual Nifty 50 closes."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA = Path("nifty_analysis/nifty50_jan_aug_2026.csv")
BASE = Path("nifty_analysis/kronos-base")
SMALL = Path("nifty_analysis/kronos-small")
OUT = Path("nifty_analysis/model_comparison.png")

df = pd.read_csv(DATA, index_col=0, parse_dates=True)
runs = [
    ("Jun-Aug 2026 (history Jan-May)", "jun_aug", "2026-06-01"),
    ("Jul-Aug 2026 (history Jan-Jun)", "jul_aug", "2026-07-01"),
]

fig, axes = plt.subplots(2, 1, figsize=(12, 9))
for ax, (title, label, start) in zip(axes, runs):
    actual = df.loc[start:]
    small = pd.read_csv(SMALL / f"predictions_{label}.csv", index_col=0, parse_dates=True)
    base = pd.read_csv(BASE / f"predictions_{label}.csv", index_col=0, parse_dates=True)

    ax.plot(df.loc[:start].index, df.loc[:start, "close"], color="black",
            linewidth=1.5, label="Actual (history)")
    ax.plot(actual.index, actual["close"], color="black", linewidth=2.2,
            label="Actual (forecast window)")
    ax.plot(small.index, small["close"], color="#1e8449", linewidth=2.0,
            label="Kronos-small forecast")
    ax.plot(base.index, base["close"], color="#c0392b", linewidth=2.0,
            label="Kronos-base forecast")
    ax.axvline(pd.Timestamp(start), color="gray", linestyle="--", linewidth=1.0)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Index level")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)

fig.suptitle("Kronos-small vs Kronos-base - Nifty 50 out-of-sample forecasts (seed 42)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved {OUT.resolve()}")
