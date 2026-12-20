"""Regenerate summary tables from the completed walk-forward study and add
diagnostic charts (model-vs-naive skill and directional bias)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nifty_base_study import aggregate, OUT_DIR, DAILY_RUNS

results = pd.read_csv(OUT_DIR / "forecasts.csv", parse_dates=["origin_date", "end_date"])
HORIZON_ORDER = ([x[4] for x in DAILY_RUNS]
                 + ["1m (4w)", "3m (13w)", "6m (26w)", "1m", "3m", "6m"])
results["horizon"] = pd.Categorical(results["horizon"], HORIZON_ORDER, ordered=True)

# ---------------------------------------------------------------- tables
by_horizon = aggregate(results, ["timeframe", "horizon_bars", "horizon"]).sort_values(
    ["timeframe", "horizon_bars"])
by_horizon.to_csv(OUT_DIR / "summary_by_horizon.csv", index=False)

common = results[results["origin_date"] >= pd.Timestamp("2017-09-01")]
common_by_horizon = aggregate(common, ["timeframe", "horizon_bars", "horizon"]).sort_values(
    ["timeframe", "horizon_bars"])
common_by_horizon.to_csv(OUT_DIR / "summary_common_period.csv", index=False)

by_trend = aggregate(results, ["timeframe", "horizon", "trend_regime"])
by_trend.to_csv(OUT_DIR / "summary_trend_regime.csv", index=False)
by_vol = aggregate(results, ["timeframe", "horizon", "vol_regime"])
by_vol.to_csv(OUT_DIR / "summary_vol_regime.csv", index=False)
by_mom = aggregate(results, ["timeframe", "horizon", "mom_regime"])
by_mom.to_csv(OUT_DIR / "summary_momentum.csv", index=False)
by_window = aggregate(results, ["timeframe", "horizon", "window_regime"])
by_window.to_csv(OUT_DIR / "summary_window_regime.csv", index=False)
by_window_vol = aggregate(results, ["timeframe", "horizon", "window_vol_regime"])
by_window_vol.to_csv(OUT_DIR / "summary_window_vol.csv", index=False)

cells = aggregate(results, ["timeframe", "horizon", "trend_regime", "vol_regime"])
cells = cells[cells["n"] >= 15].sort_values("median_mape")
cells.to_csv(OUT_DIR / "scenario_ranking.csv", index=False)

cols = ["timeframe", "horizon", "n", "median_mape", "mape", "p90_mape",
        "median_naive_mape", "beat_naive_rate", "end_dir_hit", "hit_1pct",
        "hit_2pct", "bias_end_pct", "pred_up_rate", "actual_up_rate"]
print("=== By horizon (all history) ===")
print(by_horizon[cols].round(2).to_string(index=False))
print("\n=== Common period 2017-09+ (fair cycle comparison) ===")
print(common_by_horizon[cols].round(2).to_string(index=False))

print("\n=== Daily: trend regime ===")
print(by_trend[(by_trend.timeframe == "daily")][cols].round(2).to_string(index=False))
print("\n=== Daily: volatility regime ===")
print(by_vol[(by_vol.timeframe == "daily")][cols].round(2).to_string(index=False))
print("\n=== Daily: momentum regime ===")
print(by_mom[(by_mom.timeframe == "daily")][cols].round(2).to_string(index=False))

print("\n=== Best 12 scenario cells (n>=15, median MAPE) ===")
print(cells.head(12)[["timeframe", "horizon", "trend_regime", "vol_regime", "n",
                      "median_mape", "mape", "median_naive_mape", "beat_naive_rate",
                      "end_dir_hit"]].round(2).to_string(index=False))
print("\n=== Worst 12 scenario cells ===")
print(cells.tail(12)[["timeframe", "horizon", "trend_regime", "vol_regime", "n",
                      "median_mape", "mape", "median_naive_mape", "beat_naive_rate",
                      "end_dir_hit"]].round(2).to_string(index=False))

# ---------------------------------------------------------------- charts
daily = results[results.timeframe == "daily"]

# Model vs naive forecast error scatter (daily)
fig, ax = plt.subplots(figsize=(7.5, 7))
colors = {"1w (5d)": "#1f77b4", "2w (10d)": "#2ca02c", "1m (21d)": "#ff7f0e",
          "2m (42d)": "#d62728", "3m (63d)": "#9467bd"}
for h in ["1w (5d)", "2w (10d)", "1m (21d)", "2m (42d)", "3m (63d)"]:
    sub = daily[daily.horizon == h]
    ax.scatter(sub["naive_mape"], sub["mape"], s=18, alpha=0.6, label=h, color=colors[h])
lim = [0.2, max(daily["naive_mape"].max(), daily["mape"].max()) * 1.1]
ax.plot(lim, lim, "k--", linewidth=1, label="Equal error")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("Naive last-close MAPE (%)")
ax.set_ylabel("Kronos-base MAPE (%)")
ax.set_title("Daily forecasts: Kronos-base vs random-walk baseline", fontsize=12, fontweight="bold")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(OUT_DIR / "model_vs_naive.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Beat-naive rate by horizon (daily) and by timeframe
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
d = by_horizon[by_horizon.timeframe == "daily"]
axes[0].bar(d["horizon"], d["beat_naive_rate"], color="#c0392b")
axes[0].axhline(50, color="black", linestyle="--", linewidth=1)
axes[0].set_title("Daily: % of origins beating naive baseline", fontsize=11, fontweight="bold")
axes[0].set_ylabel("% of forecasts")
axes[0].tick_params(axis="x", rotation=20)
axes[0].grid(axis="y", alpha=0.25)

c = common_by_horizon.copy()
c["key"] = c["timeframe"].astype(str).str.title() + " " + c["horizon"].astype(str)
axes[1].bar(c["key"], c["beat_naive_rate"],
            color=c["timeframe"].map({"daily": "#c0392b", "weekly": "#e67e22", "monthly": "#2980b9"}))
axes[1].axhline(50, color="black", linestyle="--", linewidth=1)
axes[1].set_title("Common period: % of origins beating naive", fontsize=11, fontweight="bold")
axes[1].tick_params(axis="x", rotation=25)
axes[1].grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "beat_naive.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Directional bias: predicted vs actual up-rate by daily horizon and trend regime
piv_pred = daily.pivot_table(values="pred_up", index="horizon", columns="trend_regime",
                             aggfunc="mean", observed=False) * 100
piv_actual = daily.pivot_table(values="actual_up", index="horizon", columns="trend_regime",
                               aggfunc="mean", observed=False) * 100
order = ["bear", "neutral", "bull"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
for ax, regime in zip(axes, order):
    x = np.arange(len(piv_pred))
    ax.bar(x - 0.2, piv_pred[regime], 0.4, label="Kronos predicts up", color="#c0392b")
    ax.bar(x + 0.2, piv_actual[regime], 0.4, label="Actual up", color="#7f8c8d")
    ax.set_title(f"{regime.capitalize()} regime at origin", fontsize=11, fontweight="bold")
    ax.set_xticks(x, piv_pred.index, rotation=20)
    ax.axhline(50, color="black", linewidth=0.8, linestyle=":")
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("% of forecasts with positive horizon return")
axes[0].legend(fontsize=8)
fig.suptitle("Directional bias by trend regime (daily bars)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "directional_bias.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved refreshed tables and charts to {OUT_DIR.resolve()}")
