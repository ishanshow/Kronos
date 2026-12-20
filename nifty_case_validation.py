"""Case validation: forecast November and December 2026 from prior data only.

Case 1: origin = last Nifty close in October 2026 (2026-10-30).
        Forecast 21 business days (Nov 2 - Nov 30, 2026) and compare with actual.
Case 2: origin = last Nifty close in November 2026 (2026-11-30).
        Forecast 21 business days (Dec 1 - Dec 30, 2026), compare the realized
        Dec 1-18 part and show the remaining projection to end-December.

Uses the recommended 1-month forecast: Kronos-base raw path (256-bar context,
sample_count=3, T=1.0, mean) blended with the regime-gated 10/90 trailing-drift
overlay, plus empirically calibrated 10-90% bands from prior realized residuals.
All inputs are strictly sliced up to the forecast origin.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nifty_improve import ANALYSIS_DIR, IMPROVED_DIR
from nifty_improve.data import load_nifty_daily
from nifty_improve.modeling import (
    ForecastConfig,
    KronosForecaster,
    blend_drift,
    blend_flat,
    drift_path,
)

OUT = IMPROVED_DIR / "cases"
OUT.mkdir(parents=True, exist_ok=True)
H = 21
CFG = ForecastConfig(context=256, temperature=1.0, top_p=0.9,
                     sample_count=3, sample_aggregate="mean", seed=42)


def causal_residual_quantiles(origin_date: pd.Timestamp, horizon: int = H) -> tuple[float, float, int]:
    """10-90% quantiles of log(actual_end / gated_end) from forecasts already ended."""
    imp = pd.read_csv(IMPROVED_DIR / "improved_forecasts.csv", parse_dates=["origin_date"])
    base = pd.read_csv(ANALYSIS_DIR / "base_study" / "forecasts.csv", parse_dates=["origin_date", "end_date"])
    base = base[base.timeframe == "daily"].copy()
    base["forecast_id"] = (base["origin_date"].dt.strftime("%Y-%m-%d") + "_"
                           + base["horizon_bars"].astype(str))
    imp = imp.merge(base[["forecast_id", "end_date"]], on="forecast_id", how="left")
    sub = imp[(imp["variant"] == "gated_old_10_90") & (imp["horizon"] == horizon)
              & (imp["period"] == "eval") & (imp["end_date"] <= origin_date)].dropna(
        subset=["end_date", "end_err_pct"])
    resid = -np.log(1.0 + sub["end_err_pct"].to_numpy(float) / 100.0)
    q10, q90 = np.quantile(resid, [0.10, 0.90])
    return float(q10), float(q90), len(resid)


def run_case(label: str, origin_limit: str, forecaster: KronosForecaster,
             full: pd.DataFrame) -> dict:
    origin = full.index[full.index <= pd.Timestamp(origin_limit)][-1]
    hist = full.loc[:origin].iloc[-256:]
    last_close = float(hist["close"].iloc[-1])
    future_idx = pd.bdate_range(start=origin, periods=H + 1)[1:]

    raw_df = forecaster.predict_path(hist, future_idx, CFG)
    raw = raw_df["close"].to_numpy(dtype=float)

    sma200 = float(hist["close"].rolling(200).mean().iloc[-1])
    trend_dist = last_close / sma200 - 1.0
    neutral = abs(trend_dist) <= 0.02
    mu = float(np.log(hist["close"]).diff().tail(252).mean())
    drift = drift_path(last_close, mu, H)
    gated = raw if neutral else blend_drift(raw, last_close, 0.1, mu)
    flat = blend_flat(raw, last_close, 0.0)

    q10, q90, n_cal = causal_residual_quantiles(origin)
    steps = np.arange(1, H + 1, dtype=float) / H
    cal_p10 = gated * np.exp(q10 * steps)
    cal_p90 = gated * np.exp(q90 * steps)

    actual_all = full["close"].reindex(future_idx)
    realized_mask = actual_all.notna()
    realized = actual_all[realized_mask]
    dates_real = future_idx[realized_mask]

    def metrics(pred_path: np.ndarray) -> dict:
        p = pred_path[realized_mask.to_numpy()]
        a = realized.to_numpy(dtype=float)
        err = p - a
        end_pred, end_act = float(p[-1]), float(a[-1])
        return {
            "n_actual_days": len(a),
            "MAPE (%)": float(np.mean(np.abs(err / a)) * 100.0),
            "MAE (pts)": float(np.mean(np.abs(err))),
            "RMSE (pts)": float(np.sqrt(np.mean(err ** 2))),
            "End pred": end_pred,
            "End actual": end_act,
            "End error (pts)": float(end_pred - end_act),
            "End error (%)": float((end_pred / end_act - 1.0) * 100.0),
            "Direction correct": int(np.sign(end_pred - last_close) == np.sign(end_act - last_close)),
            "Within +/-2% at last actual": int(abs(end_pred / end_act - 1.0) <= 0.02),
        }

    out = pd.DataFrame({
        "date": future_idx,
        "nifty_raw": raw,
        "nifty_gated": gated,
        "nifty_drift_only": drift,
        "nifty_flat": flat,
        "nifty_actual": actual_all.to_numpy(dtype=float),
        "cal_p10": cal_p10,
        "cal_p90": cal_p90,
    })
    out.to_csv(OUT / f"{label}_forecast_vs_actual.csv", index=False)

    summary = {
        "case": label,
        "origin_date": str(origin.date()),
        "origin_close": last_close,
        "horizon_business_days": H,
        "forecast_end_date": str(future_idx[-1].date()),
        "actual_days_available": int(realized_mask.sum()),
        "last_actual_date": str(dates_real[-1].date()) if len(dates_real) else None,
        "last_actual_close": float(realized.iloc[-1]) if len(realized) else np.nan,
        "trend_dist": trend_dist,
        "regime": "neutral" if neutral else ("bull" if trend_dist > 0 else "bear"),
        "trailing_drift_daily_pct": mu * 100.0,
        "raw_end": float(raw[-1]),
        "gated_end": float(gated[-1]),
        "cal_q10": q10,
        "cal_q90": q90,
        "cal_n": n_cal,
        "cal_end_p10": float(cal_p10[-1]),
        "cal_end_p90": float(cal_p90[-1]),
        "band_path_cover_%": float(np.mean(
            (realized.to_numpy() >= cal_p10[realized_mask.to_numpy()])
            & (realized.to_numpy() <= cal_p90[realized_mask.to_numpy()])) * 100.0)
        if len(realized) else np.nan,
        "band_end_cover": int(cal_p10[-1] <= realized.iloc[-1] <= cal_p90[-1]) if len(realized) else -1,
    }
    for name, path in [("raw", raw), ("gated", gated), ("drift", drift), ("flat", flat)]:
        for k, v in metrics(path).items():
            summary[f"{name}_{k}"] = v
    pd.DataFrame([summary]).to_csv(OUT / f"{label}_metrics.csv", index=False)

    # ------------------------------------------------------------ chart
    hist_plot = hist.iloc[-70:]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(hist_plot.index, hist_plot["close"], color="black", lw=1.5, label="Nifty 50 history")
    ax.plot(future_idx, raw, color="#7f8c8d", lw=1.2, ls="--", label="Raw Kronos (mean of 3 samples)")
    ax.plot(future_idx, gated, color="#c0392b", lw=2.0, label="Gated 10/90 forecast (recommended)")
    ax.fill_between(future_idx, cal_p10, cal_p90, color="#e67e22", alpha=0.15,
                    label="Calibrated 10-90% band")
    if len(realized):
        ax.plot(dates_real, realized, color="#1f77b4", lw=2.2, marker="o", ms=3,
                label="Actual close")
    ax.axvline(origin, color="black", ls=":", lw=1)
    ax.set_title(f"{label.upper()} case — origin {origin.date()} close {last_close:,.0f} "
                 f"({summary['regime']} regime)", fontweight="bold")
    ax.set_ylabel("Nifty 50")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / f"{label}_forecast_vs_actual.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== {label.upper()} ===")
    print(f"origin {origin.date()} close {last_close:.1f} | regime={summary['regime']} "
          f"trend_dist={trend_dist:+.2%} mu={mu*100:+.3f}%/day")
    print(f"raw end {raw[-1]:.0f} | gated end {gated[-1]:.0f} | cal band "
          f"{cal_p10[-1]:.0f}-{cal_p90[-1]:.0f} (prior residual n={n_cal}, q10={q10:+.2%}, q90={q90:+.2%})")
    for name in ["raw", "gated", "drift", "flat"]:
        s = summary
        print(f"  {name:5s}: MAPE {s[f'{name}_MAPE (%)']:.2f}%  MAE {s[f'{name}_MAE (pts)']:.0f}  "
              f"RMSE {s[f'{name}_RMSE (pts)']:.0f}  end_pred {s[f'{name}_End pred']:.0f}  "
              f"end_actual {s[f'{name}_End actual']:.0f}  end_err {s[f'{name}_End error (%)']:+.2f}%  "
              f"dir {s[f'{name}_Direction correct']}  hit2 {s[f'{name}_Within +/-2% at last actual']}  "
              f"band_cover {s['band_path_cover_%']:.0f}%")
    return summary


def main():
    full = load_nifty_daily(extended=True)
    forecaster = KronosForecaster(device=None)
    summaries = [
        run_case("nov_2026", "2026-10-31", forecaster, full),
        run_case("dec_2026", "2026-11-30", forecaster, full),
    ]
    pd.DataFrame(summaries).to_csv(OUT / "case_summary.csv", index=False)
    print(f"\nSaved case outputs to {OUT.resolve()}")


if __name__ == "__main__":
    main()
