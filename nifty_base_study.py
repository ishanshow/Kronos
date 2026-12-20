"""Walk-forward study of Kronos-base on Nifty 50 across horizons, bar cycles
and market regimes.

For every rolling origin the model sees only the preceding `context` bars and
recursively generates the next `horizon` bars. Forecasts are compared with the
actual Nifty closes and grouped by ex-ante regime (known at forecast time) and
ex-post window type.
"""

import argparse
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap

from model import Kronos, KronosPredictor, KronosTokenizer

SEED = 42
DATA_PATH = Path("nifty_analysis/nifty50_2007_2026.csv")
OUT_DIR = Path("nifty_analysis/base_study")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["open", "high", "low", "close", "volume", "amount"]
MODEL_ID = "NeoQuasar/Kronos-base"
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-base"

# (timeframe, horizon bars, stride bars, context bars, label)
DAILY_RUNS = [
    ("daily", 5, 30, 256, "1w (5d)"),
    ("daily", 10, 45, 256, "2w (10d)"),
    ("daily", 21, 30, 256, "1m (21d)"),
    ("daily", 42, 45, 256, "2m (42d)"),
    ("daily", 63, 60, 256, "3m (63d)"),
]
WEEKLY_RUNS = [
    ("weekly", 4, 8, 256, "1m (4w)"),
    ("weekly", 13, 8, 256, "3m (13w)"),
    ("weekly", 26, 13, 256, "6m (26w)"),
]
MONTHLY_RUNS = [
    ("monthly", 1, 3, 120, "1m"),
    ("monthly", 3, 3, 120, "3m"),
    ("monthly", 6, 3, 120, "6m"),
]

REGIME_PARAMS = {
    "daily": dict(trend_win=200, mom_win=63, vol_win=252, ann=252),
    "weekly": dict(trend_win=40, mom_win=13, vol_win=52, ann=52),
    "monthly": dict(trend_win=12, mom_win=3, vol_win=24, ann=12),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_frames() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    df.index.name = "timestamps"
    agg = {
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum", "amount": "sum",
    }
    weekly = df.resample("W-FRI").agg(agg).dropna()
    monthly = df.resample("ME").agg(agg).dropna()
    return {"daily": df, "weekly": weekly, "monthly": monthly}


def add_regimes(bar: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    p = REGIME_PARAMS[timeframe]
    close = bar["close"]
    ret = close.pct_change()
    sma = close.rolling(p["trend_win"]).mean()
    vol = ret.rolling(21).std()
    vol_med = vol.rolling(p["vol_win"], min_periods=max(20, p["vol_win"] // 4)).median()
    mom = close.pct_change(p["mom_win"])
    mom_z = mom / (vol * math.sqrt(p["mom_win"]))

    out = bar.copy()
    out["trend_regime"] = np.where(
        close > sma * 1.02, "bull", np.where(close < sma * 0.98, "bear", "neutral")
    )
    out["vol_regime"] = np.where(
        vol > vol_med * 1.25, "high", np.where(vol < vol_med * 0.75, "low", "normal")
    )
    out["mom_regime"] = np.where(
        mom_z > 0.5, "up", np.where(mom_z < -0.5, "down", "flat")
    )
    out["vol_bar"] = vol
    out["sma"] = sma
    out["mom_z"] = mom_z
    return out


def window_stats(close: np.ndarray, origin_close: float, vol_origin: float,
                 ann: int, horizon: int) -> dict:
    log_ret = np.diff(np.log(np.r_[origin_close, close]))
    window_vol = float(np.std(log_ret, ddof=1)) if len(log_ret) > 1 else 0.0
    fwd_ret = float(close[-1] / origin_close - 1.0)
    denom = max(vol_origin * math.sqrt(horizon), 1e-9)
    z = fwd_ret / denom
    window_regime = "up" if z > 0.5 else "down" if z < -0.5 else "flat"

    x = np.arange(len(close) + 1, dtype=float)
    y = np.log(np.r_[origin_close, close])
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    vol_ratio = window_vol / vol_origin if vol_origin > 0 else np.nan
    vol_regime = "high" if vol_ratio > 1.3 else "low" if vol_ratio < 0.7 else "normal"
    return {
        "fwd_return_pct": fwd_ret * 100,
        "window_z": z,
        "window_regime": window_regime,
        "window_vol_ann": window_vol * math.sqrt(ann) * 100,
        "window_vol_ratio": vol_ratio,
        "window_vol_regime": vol_regime,
        "window_trend_r2": r2,
    }


def run_forecast(predictor, bar: pd.DataFrame, timeframe: str, i: int, horizon: int,
                 context: int, label: str) -> dict | None:
    p = REGIME_PARAMS[timeframe]
    hist = bar.iloc[i - context:i]
    future = bar.iloc[i:i + horizon]
    origin_close = float(hist["close"].iloc[-1])
    vol_origin = float(hist["vol_bar"].iloc[-1])

    set_seed(SEED)
    pred_df = predictor.predict(
        df=hist[FEATURES],
        x_timestamp=hist.index.to_series(),
        y_timestamp=future.index.to_series(),
        pred_len=horizon,
        T=1.0,
        top_p=0.9,
        sample_count=3,
        verbose=False,
    )
    pred = pred_df["close"].to_numpy(dtype=float)
    actual = future["close"].to_numpy(dtype=float)
    if not np.isfinite(pred).all() or not np.isfinite(actual).all():
        return None

    mape = float(np.mean(np.abs(pred / actual - 1.0)) * 100)
    naive_mape = float(np.mean(np.abs(origin_close / actual - 1.0)) * 100)
    end_err_pct = float((pred[-1] / actual[-1] - 1.0) * 100)
    stats = window_stats(actual, origin_close, vol_origin, p["ann"], horizon)

    return {
        "timeframe": timeframe,
        "horizon_bars": horizon,
        "horizon": label,
        "origin_date": hist.index[-1],
        "end_date": future.index[-1],
        "n_context": len(hist),
        "origin_close": origin_close,
        "pred_end": float(pred[-1]),
        "actual_end": float(actual[-1]),
        "mape": mape,
        "naive_mape": naive_mape,
        "skill_mape": naive_mape - mape,
        "mae_pct": float(np.mean(np.abs(pred - actual)) / origin_close * 100),
        "rmse_pct": float(np.sqrt(np.mean((pred - actual) ** 2)) / origin_close * 100),
        "end_err_pct": end_err_pct,
        "abs_end_err_pct": abs(end_err_pct),
        "pred_up": int(pred[-1] > origin_close),
        "actual_up": int(actual[-1] > origin_close),
        "end_dir_hit": int(np.sign(pred[-1] - origin_close) == np.sign(actual[-1] - origin_close)),
        "path_dir_hit": float(np.mean(
            np.sign(np.diff(pred)) == np.sign(np.diff(actual))
        ) * 100),
        "hit_1pct": int(abs(end_err_pct) <= 1.0),
        "hit_2pct": int(abs(end_err_pct) <= 2.0),
        "range_cover": float(np.mean((actual >= pred.min()) & (actual <= pred.max()))),
        "pred_range_pct": float((pred.max() - pred.min()) / origin_close * 100),
        "actual_range_pct": float((actual.max() - actual.min()) / origin_close * 100),
        "trend_regime": bar["trend_regime"].iloc[i - 1],
        "vol_regime": bar["vol_regime"].iloc[i - 1],
        "mom_regime": bar["mom_regime"].iloc[i - 1],
        "mom_z": float(bar["mom_z"].iloc[i - 1]),
        **stats,
    }


def aggregate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    g = df.groupby(group_cols, dropna=False, observed=True).agg(
        n=("mape", "size"),
        mape=("mape", "mean"),
        median_mape=("mape", "median"),
        p90_mape=("mape", lambda s: float(np.percentile(s, 90))),
        naive_mape=("naive_mape", "mean"),
        median_naive_mape=("naive_mape", "median"),
        rmse_pct=("rmse_pct", "mean"),
        mae_pct=("mae_pct", "mean"),
        end_dir_hit=("end_dir_hit", "mean"),
        path_dir_hit=("path_dir_hit", "mean"),
        hit_1pct=("hit_1pct", "mean"),
        hit_2pct=("hit_2pct", "mean"),
        abs_end_err_pct=("abs_end_err_pct", "mean"),
        bias_end_pct=("end_err_pct", "mean"),
        median_end_err_pct=("end_err_pct", "median"),
        skill_mape=("skill_mape", "mean"),
        beat_naive_rate=("skill_mape", lambda s: float((s > 0).mean())),
        range_cover=("range_cover", "mean"),
        pred_up_rate=("pred_up", "mean"),
        actual_up_rate=("actual_up", "mean"),
    ).reset_index()
    # path_dir_hit is already a percentage in run_forecast
    for col in ["end_dir_hit", "hit_1pct", "hit_2pct", "range_cover",
                "pred_up_rate", "actual_up_rate", "beat_naive_rate"]:
        g[col] = g[col] * 100
    return g


def heatmap(piv: pd.DataFrame, counts: pd.DataFrame, title: str, path: Path,
            fmt: str = "{:.1f}", cmap: str = "RdYlGn_r") -> None:
    data = piv.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.6 + 2.0 * data.shape[1], 0.7 + 0.65 * data.shape[0]))
    im = ax.imshow(data, cmap=cmap, aspect="auto")
    ax.set_xticks(range(data.shape[1]), piv.columns, rotation=25, ha="right")
    ax.set_yticks(range(data.shape[0]), piv.index)
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            val = data[r, c]
            n = counts.iloc[r, c]
            if np.isfinite(val):
                color = "white" if val > np.nanmax(data) * 0.65 else "black"
                ax.text(c, r, f"{fmt.format(val)}\n(n={int(n)})", ha="center",
                        va="center", fontsize=8, color=color)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny smoke test")
    args = parser.parse_args()

    frames = load_frames()
    for tf, bar in frames.items():
        print(f"{tf}: {len(bar)} bars {bar.index.min().date()} -> {bar.index.max().date()}", flush=True)
    frames = {tf: add_regimes(bar, tf) for tf, bar in frames.items()}

    runs = DAILY_RUNS + WEEKLY_RUNS + MONTHLY_RUNS
    if args.quick:
        runs = [("daily", 21, 40, 256, "1m (21d)"),
                ("weekly", 4, 26, 256, "1m (4w)"),
                ("monthly", 3, 6, 120, "3m")]
        global_start = time.time()
        quick_rows = []
        tok = KronosTokenizer.from_pretrained(TOKENIZER_ID)
        model = Kronos.from_pretrained(MODEL_ID)
        predictor = KronosPredictor(model, tok, max_context=512)
        for tf, h, stride, ctx, label in runs:
            bar = frames[tf]
            starts = list(range(ctx, min(len(bar) - h + 1, ctx + 3 * stride), stride))[:3]
            for i in starts:
                row = run_forecast(predictor, bar, tf, i, h, ctx, label)
                if row:
                    quick_rows.append(row)
                    print(f"  {tf} {label} {row['origin_date'].date()}: MAPE {row['mape']:.2f}%", flush=True)
        print(pd.DataFrame(quick_rows)[["timeframe", "horizon", "origin_date", "mape",
                                        "end_dir_hit", "end_err_pct"]].to_string(index=False), flush=True)
        print(f"quick run completed in {time.time() - global_start:.1f}s", flush=True)
        return

    print(f"\nLoading {MODEL_ID}...", flush=True)
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
    model = Kronos.from_pretrained(MODEL_ID)
    predictor = KronosPredictor(model, tokenizer, max_context=512)

    total_forecasts = 0
    for tf, h, stride, ctx, label in runs:
        n = len(range(ctx, frames[tf].shape[0] - h + 1, stride))
        total_forecasts += n
        print(f"  {tf} {label}: {n} origins", flush=True)
    print(f"Total forecasts: {total_forecasts}\n", flush=True)

    rows = []
    done = 0
    start = time.time()
    for tf, h, stride, ctx, label in runs:
        bar = frames[tf]
        origins = range(ctx, len(bar) - h + 1, stride)
        print(f"\n=== {tf} {label} (h={h}, stride={stride}) ===", flush=True)
        for i in origins:
            row = run_forecast(predictor, bar, tf, i, h, ctx, label)
            done += 1
            if row is None:
                continue
            rows.append(row)
            if done % 10 == 0 or done == total_forecasts:
                elapsed = time.time() - start
                eta = elapsed / done * (total_forecasts - done)
                print(f"  [{done}/{total_forecasts}] {tf} {label} {row['origin_date'].date()} "
                      f"MAPE={row['mape']:.2f}%  elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m",
                      flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "forecasts.csv", index=False)
    print(f"\nSaved {len(results)} forecasts to {OUT_DIR / 'forecasts.csv'}", flush=True)

    # ------------------------------------------------------------------ tables
    by_horizon = aggregate(results, ["timeframe", "horizon_bars", "horizon"])
    by_horizon = by_horizon.sort_values(["timeframe", "horizon_bars"])
    by_horizon.to_csv(OUT_DIR / "summary_by_horizon.csv", index=False)

    # Fair cross-cycle comparison: monthly bars only start in 2017, so restrict
    # all timeframes to the common 2017-09 onward evaluation window.
    common = results[pd.to_datetime(results["origin_date"]) >= pd.Timestamp("2017-09-01")]
    common_by_horizon = aggregate(common, ["timeframe", "horizon_bars", "horizon"])
    common_by_horizon = common_by_horizon.sort_values(["timeframe", "horizon_bars"])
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

    # Rank scenario cells (avoid tiny samples), robustly by median error
    cells = aggregate(results, ["timeframe", "horizon", "trend_regime", "vol_regime"])
    cells = cells[cells["n"] >= 15].sort_values("median_mape")
    cells.to_csv(OUT_DIR / "scenario_ranking.csv", index=False)

    print("\n=== By horizon (all history) ===")
    print(by_horizon.round(2).to_string(index=False), flush=True)
    print("\n=== Common period 2017-09 onward ===")
    print(common_by_horizon.round(2).to_string(index=False), flush=True)
    print("\n=== Daily by trend regime ===")
    print(by_trend[by_trend.timeframe == "daily"].round(2).to_string(index=False), flush=True)
    print("\n=== Daily by volatility regime ===")
    print(by_vol[by_vol.timeframe == "daily"].round(2).to_string(index=False), flush=True)
    print("\n=== Daily by momentum regime ===")
    print(by_mom[by_mom.timeframe == "daily"].round(2).to_string(index=False), flush=True)
    print("\n=== Daily by realized window regime ===")
    print(by_window[by_window.timeframe == "daily"].round(2).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ charts
    daily = results[results["timeframe"] == "daily"].copy()
    daily["horizon"] = pd.Categorical(
        daily["horizon"], [x[4] for x in DAILY_RUNS], ordered=True
    )

    # MAPE by horizon: model vs naive (medians resist crisis outliers)
    fig, ax = plt.subplots(figsize=(11, 5))
    hz = by_horizon[by_horizon.timeframe == "daily"]
    x = np.arange(len(hz))
    ax.bar(x - 0.2, hz["median_mape"], 0.4, label="Kronos-base", color="#c0392b")
    ax.bar(x + 0.2, hz["median_naive_mape"], 0.4, label="Naive last close", color="#7f8c8d")
    ax.set_xticks(x, hz["horizon"])
    ax.set_ylabel("Median MAPE (%)")
    ax.set_title("Kronos-base daily-bar accuracy by forecast horizon (2008-2026 walk-forward)",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mape_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Heatmap: median MAPE by horizon x trend regime
    piv = daily.pivot_table(values="mape", index="horizon", columns="trend_regime",
                            aggfunc="median", observed=False)
    cnt = daily.pivot_table(values="mape", index="horizon", columns="trend_regime",
                            aggfunc="size", observed=False)
    trend_order = ["bear", "neutral", "bull"]
    piv, cnt = piv.reindex(columns=trend_order), cnt.reindex(columns=trend_order)
    heatmap(piv, cnt, "Daily median MAPE (%) by horizon and ex-ante trend regime",
            OUT_DIR / "heatmap_trend.png")

    # Heatmap: median MAPE by horizon x vol regime
    piv = daily.pivot_table(values="mape", index="horizon", columns="vol_regime",
                            aggfunc="median", observed=False)
    cnt = daily.pivot_table(values="mape", index="horizon", columns="vol_regime",
                            aggfunc="size", observed=False)
    vol_order = ["low", "normal", "high"]
    piv, cnt = piv.reindex(columns=vol_order), cnt.reindex(columns=vol_order)
    heatmap(piv, cnt, "Daily median MAPE (%) by horizon and ex-ante volatility regime",
            OUT_DIR / "heatmap_vol.png")

    # Heatmap: horizon-end direction hit rate
    piv = daily.pivot_table(values="end_dir_hit", index="horizon", columns="trend_regime",
                            aggfunc="mean", observed=False) * 100
    cnt = daily.pivot_table(values="end_dir_hit", index="horizon", columns="trend_regime",
                            aggfunc="size", observed=False)
    piv, cnt = piv.reindex(columns=trend_order), cnt.reindex(columns=trend_order)
    heatmap(piv, cnt, "Daily horizon-end direction hit rate (%) by horizon and trend regime",
            OUT_DIR / "heatmap_direction.png", fmt="{:.0f}")

    # Timeframe comparison on the common 2017-09+ period
    fig, ax = plt.subplots(figsize=(12, 5))
    comp = common_by_horizon.copy()
    comp["key"] = comp["timeframe"].str.title() + " " + comp["horizon"]
    colors = comp["timeframe"].map({"daily": "#c0392b", "weekly": "#e67e22", "monthly": "#2980b9"})
    ax.bar(comp["key"], comp["median_mape"], color=colors)
    ax.set_ylabel("Median MAPE (%)")
    ax.set_title("Bar-frequency comparison on common period (2017-09 to 2026), Kronos-base",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cycle_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Yearly median MAPE for daily 1m / 3m horizons
    daily["year"] = pd.to_datetime(daily["origin_date"]).dt.year
    yearly = daily[daily.horizon.isin(["1m (21d)", "3m (63d)"])].groupby(
        ["year", "horizon"], observed=True).agg(mape=("mape", "median"), n=("mape", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    for label, color in [("1m (21d)", "#2980b9"), ("3m (63d)", "#c0392b")]:
        sub = yearly[yearly.horizon == label]
        ax.plot(sub["year"], sub["mape"], marker="o", label=label, color=color, linewidth=1.8)
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel("Forecast origin year")
    ax.set_title("Daily forecast accuracy over time (2010-2026)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "yearly_mape.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Best / worst scenarios
    best = cells.head(10)
    worst = cells.tail(10)
    print("\n=== Best scenario cells (n>=15, lowest MAPE) ===")
    print(best.round(2).to_string(index=False), flush=True)
    print("\n=== Hardest scenario cells (n>=15, highest MAPE) ===")
    print(worst.round(2).to_string(index=False), flush=True)
    print(f"\nCompleted in {(time.time() - start)/60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
