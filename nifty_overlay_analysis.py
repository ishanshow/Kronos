"""Evaluate indicator-based overlays on top of Kronos-base forecasts.

All corrections are evaluated on the same walk-forward windows, with parameter
selection on 2008-2017 and reporting on 2018-2026.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("nifty_analysis/base_study")
OUT = Path("nifty_analysis/overlay")
DEV_END = pd.Timestamp("2018-01-01")
EPS = 1e-9


# ------------------------------------------------------------------ data
nifty = pd.read_csv("nifty_analysis/nifty50_2007_2026.csv", index_col=0, parse_dates=True)
close, high, low = nifty["close"], nifty["high"], nifty["low"]
ret = close.pct_change()
sma50 = close.rolling(50).mean()
sma200 = close.rolling(200).mean()
vol21 = ret.rolling(21).std()
vol_med = vol21.rolling(252, min_periods=60).median()
vol_ratio = vol21 / vol_med
trend_dist = close / sma200 - 1
golden = sma50 / sma200 - 1
sma50_slope = sma50.pct_change(20)
mom21 = close.pct_change(21)
mom63 = close.pct_change(63)

delta = close.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rsi14 = 100 - 100 / (1 + gain / (loss + EPS))

tr = pd.concat([high - low, (high - close.shift()).abs(),
                (low - close.shift()).abs()], axis=1).max(axis=1)
atr_pct = tr.rolling(14).mean() / close

ext = pd.read_csv(OUT / "external_features.csv", index_col=0, parse_dates=True)
ext = ext.reindex(nifty.index).ffill()
bank_rs21 = ext["banknifty"].pct_change(21) - close.pct_change(21)

features = pd.DataFrame(index=nifty.index)
features["trend_dist"] = trend_dist
features["golden"] = golden
features["sma50_slope"] = sma50_slope
features["vol21"] = vol21
features["vol_ratio"] = vol_ratio
features["mom21_z"] = mom21 / (vol21 * np.sqrt(21))
features["mom63_z"] = mom63 / (vol21 * np.sqrt(63))
features["rsi_c"] = (rsi14 - 50) / 50
features["atr_pct"] = atr_pct
for c in ["vix", "vix_pct", "vix_chg5", "spx_ret21", "usdinr_ret21",
          "crude_ret21", "us10y_chg21", "dxy_ret21"]:
    features[c] = ext[c]
features["bank_rs21"] = bank_rs21
features["ret252"] = close.pct_change(252) / 252  # daily drift estimate

FILL = {"vix_pct": 0.5, "vol_ratio": 1.0, "rsi_c": 0.0, "atr_pct": 0.01}
features = features.fillna(FILL).fillna(0.0)

# ------------------------------------------------------------------ forecasts
meta = pd.read_csv(OUT / "meta.csv", parse_dates=["origin_date"])
paths = pd.read_csv(OUT / "paths.csv", parse_dates=["origin_date", "date"])
base = pd.read_csv(BASE / "forecasts.csv", parse_dates=["origin_date"])
base = base[(base.timeframe == "daily") & base.horizon.isin(["1m (21d)", "3m (63d)"])]
base = base[["origin_date", "horizon_bars", "trend_regime", "vol_regime",
             "mom_regime", "naive_mape", "end_err_pct", "pred_end", "actual_end"]]

meta = meta.merge(base, left_on=["origin_date", "horizon"],
                  right_on=["origin_date", "horizon_bars"], suffixes=("", "_base"))
meta = meta.sort_values(["origin_date", "horizon"]).reset_index(drop=True)
meta["forecast_id"] = meta["origin_date"].dt.strftime("%Y-%m-%d") + "_" + meta["horizon"].astype(str)
meta = meta.merge(features, left_on="origin_date", right_index=True, how="left")

meta["r_pred"] = np.log(meta["pred_end_base"] / meta["origin_close"])
meta["r_actual"] = np.log(meta["actual_end"] / meta["origin_close"])
meta["h"] = meta["horizon"].astype(int)
meta["sqrt_h"] = np.sqrt(meta["h"])
meta["trend_score"] = np.clip(
    0.5 * np.tanh(meta["trend_dist"] / (2 * meta["vol21"] + EPS))
    + 0.3 * np.tanh(meta["mom63_z"])
    + 0.2 * np.tanh(meta["sma50_slope"] / (meta["vol21"] * np.sqrt(20) + EPS)),
    -1, 1)
meta["trend_delta"] = meta["trend_score"] * meta["vol21"] * meta["sqrt_h"]

pred_mat = paths.pivot(index="forecast_id", columns="step", values="pred_base")
actual_mat = paths.pivot(index="forecast_id", columns="step", values="actual")
meta = meta[meta["forecast_id"].isin(pred_mat.index)].reset_index(drop=True)
meta["dev"] = meta["origin_date"] < DEV_END


def ramp_predict(pred: np.ndarray, origin_close: float, delta_end: float) -> np.ndarray:
    h = len(pred)
    lr = np.log(pred / origin_close)
    ramp = np.arange(1, h + 1) / h
    return origin_close * np.exp(lr + delta_end * ramp)


def blend_flat(pred: np.ndarray, origin_close: float, w: float) -> np.ndarray:
    return w * pred + (1 - w) * origin_close


def blend_drift(pred: np.ndarray, origin_close: float, w: float, mu: float) -> np.ndarray:
    steps = np.arange(1, len(pred) + 1)
    return w * pred + (1 - w) * origin_close * np.exp(mu * steps)


def metrics(pred: np.ndarray, actual: np.ndarray, origin_close: float,
            naive_mape: float) -> dict:
    mape = float(np.mean(np.abs(pred / actual - 1)) * 100)
    end_err = float(pred[-1] / actual[-1] - 1)
    return {
        "mape": mape,
        "end_err_pct": end_err * 100,
        "end_dir_hit": int(np.sign(pred[-1] - origin_close) == np.sign(actual[-1] - origin_close)),
        "hit_2pct": int(abs(end_err) <= 0.02),
        "beat_naive": int(mape < naive_mape),
    }


# ------------------------------------------------------------------ variants
records = []
for i, row in meta.iterrows():
    pred = pred_mat.loc[row.forecast_id].dropna().to_numpy()
    actual = actual_mat.loc[row.forecast_id].dropna().to_numpy()
    h = row.h
    oc = row.origin_close
    naive_mape = row.naive_mape

    variants = {"baseline": pred}

    # Expanding bias correction, all regimes
    prior = meta.iloc[:i]
    prior_h = prior[prior.h == h]
    bias_all = 0.0
    bias_reg = 0.0
    if len(prior_h) >= 60:
        err = (prior_h.r_actual - prior_h.r_pred).clip(-0.15, 0.15)
        bias_all = float(np.clip(np.median(err), -0.10, 0.10))
        same_reg = prior_h[prior_h.trend_regime == row.trend_regime]
        bias_reg = float(np.clip(np.median(same_reg.r_actual - same_reg.r_pred), -0.10, 0.10)) \
            if len(same_reg) >= 25 else bias_all
    variants["bias_all"] = ramp_predict(pred, oc, bias_all)
    variants["bias_regime"] = ramp_predict(pred, oc, bias_reg)

    # Trend tilt grid
    for alpha in [0.25, 0.5, 0.75, 1.0, 1.5]:
        variants[f"trend_{alpha}"] = ramp_predict(pred, oc, alpha * row.trend_delta)
        variants[f"trend_gated_{alpha}"] = ramp_predict(
            pred, oc, alpha * row.trend_delta if row.trend_regime != "neutral" else 0.0)
        variants[f"bias_trend_{alpha}"] = ramp_predict(
            pred, oc, bias_reg + alpha * row.trend_delta if row.trend_regime != "neutral" else bias_reg)

    # Blends and pure baselines
    variants["flat_only"] = blend_flat(pred, oc, 0.0)
    variants["drift_only"] = blend_drift(pred, oc, 0.0, row.ret252)
    for w in [0.1, 0.25, 0.5, 0.75]:
        variants[f"blend_flat_{w}"] = blend_flat(pred, oc, w)
        variants[f"blend_drift_{w}"] = blend_drift(pred, oc, w, row.ret252)
        variants[f"blend_drift_gated_{w}"] = (
            pred if row.trend_regime == "neutral"
            else blend_drift(pred, oc, w, row.ret252))
    variants["gated_lowvol_drift"] = (
        pred if row.trend_regime == "neutral"
        else blend_drift(pred, oc, 0.0, row.ret252)
        if (row.trend_regime == "bull" and row.vol_regime == "low")
        else blend_drift(pred, oc, 0.1, row.ret252))

    # Walk-forward ridge stacking on indicators
    feat_cols = ["r_pred", "trend_dist", "golden", "mom21_z", "mom63_z", "vol_ratio",
                 "rsi_c", "atr_pct", "vix_pct", "vix_chg5", "spx_ret21",
                 "usdinr_ret21", "crude_ret21", "bank_rs21", "h"]
    if i >= 80:
        train = meta.iloc[:i]
        Xtr = train[feat_cols].to_numpy(dtype=float)
        ytr = train["r_actual"].to_numpy(dtype=float)
        mu_x, sd_x = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9
        Xtr = (Xtr - mu_x) / sd_x
        Xtr = np.column_stack([np.ones(len(Xtr)), Xtr])
        lam = 5.0
        reg = np.eye(Xtr.shape[1]) * lam
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ ytr)
        xi = ((row[feat_cols].to_numpy(dtype=float) - mu_x) / sd_x)
        xi = np.r_[1.0, xi]
        r_hat = float(xi @ beta)
        delta_stack = float(np.clip(r_hat - row.r_pred, -0.15, 0.15))
        variants["stack_ridge"] = ramp_predict(pred, oc, delta_stack)

    for name, p in variants.items():
        m = metrics(p, actual, oc, naive_mape)
        records.append({"variant": name, "period": "dev" if row.dev else "eval",
                        "horizon": h, "forecast_id": row.forecast_id,
                        "origin_date": row.origin_date,
                        "trend_regime": row.trend_regime, "vol_regime": row.vol_regime,
                        **m})

res = pd.DataFrame(records)
res.to_csv(OUT / "overlay_forecasts.csv", index=False)

base_map = res[res.variant == "baseline"][["forecast_id", "horizon", "period", "mape"]]
base_map = base_map.rename(columns={"mape": "baseline_mape"})
res = res.merge(base_map, on=["forecast_id", "horizon", "period"], how="left")
res["win_vs_base"] = res["mape"] < res["baseline_mape"]

# ------------------------------------------------------------------ selection
FIXED = ["baseline", "flat_only", "drift_only", "bias_all", "bias_regime", "stack_ridge",
         "blend_flat_0.1", "blend_flat_0.25", "blend_flat_0.5", "blend_flat_0.75",
         "blend_drift_0.1", "blend_drift_0.25", "blend_drift_0.5", "blend_drift_0.75",
         "blend_drift_gated_0.1", "blend_drift_gated_0.25",
         "blend_drift_gated_0.5", "blend_drift_gated_0.75",
         "gated_lowvol_drift"]
ALPHAS = [0.25, 0.5, 0.75, 1.0, 1.5]

dev = res[res.period == "dev"]
sel = {}
for h in [21, 63]:
    d = dev[dev.horizon == h]
    for family in ["trend", "trend_gated", "bias_trend"]:
        scores = {a: d[d.variant == f"{family}_{a}"].mape.median() for a in ALPHAS}
        sel[(family, h)] = min(scores, key=scores.get)
print("Selected alphas on 2008-2017 (by median MAPE):", flush=True)
for (family, h), a in sel.items():
    print(f"  {family:10s} h={h}: alpha={a}", flush=True)

chosen = set(FIXED)
for (family, h), a in sel.items():
    chosen.add(f"{family}_{a}")
res_chosen = res[res.variant.isin(chosen)].copy()

summary = res_chosen.groupby(["variant", "horizon", "period"]).agg(
    n=("mape", "size"),
    median_mape=("mape", "median"),
    mean_mape=("mape", "mean"),
    end_dir=("end_dir_hit", "mean"),
    hit_2=("hit_2pct", "mean"),
    beat_naive=("beat_naive", "mean"),
    win_vs_base=("win_vs_base", "mean"),
    bias_end=("end_err_pct", "mean"),
).reset_index()
for c in ["end_dir", "hit_2", "beat_naive", "win_vs_base"]:
    summary[c] *= 100
summary.to_csv(OUT / "overlay_summary.csv", index=False)

ev = summary[summary.period == "eval"].copy()
base_eval = ev[ev.variant == "baseline"].set_index("horizon")
ev["d_mape_vs_base"] = ev.apply(
    lambda r: r.median_mape - base_eval.loc[r.horizon, "median_mape"], axis=1)
ev["d_dir_vs_base"] = ev.apply(
    lambda r: r.end_dir - base_eval.loc[r.horizon, "end_dir"], axis=1)
ev = ev.sort_values(["horizon", "median_mape"])
print("\n=== Evaluation period 2018-2026 (selected variants) ===", flush=True)
print(ev[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
          "hit_2", "beat_naive", "win_vs_base", "bias_end",
          "d_mape_vs_base", "d_dir_vs_base"]]
      .round(2).to_string(index=False), flush=True)

# Overlay chosen on 2008-2017: use the raw model in neutral regimes, and a
# light 10% model / 90% trailing-drift blend when the market is in a bull or
# bear regime. This keeps the neutral sweet spot and removes the trend fade.
CHOSEN = {21: "blend_drift_gated_0.1", 63: "blend_drift_gated_0.1"}

print("\n=== Chosen overlay by regime (eval) ===", flush=True)
reg_rows = []
for h in [21, 63]:
    best = CHOSEN[h]
    print(f"  h={h}: chosen variant = {best}", flush=True)
    sub = res[(res.period == "eval") & (res.horizon == h) &
              (res.variant.isin(["baseline", best]))]
    agg = sub.groupby(["variant", "trend_regime"]).agg(
        n=("mape", "size"), median_mape=("mape", "median"),
        end_dir=("end_dir_hit", "mean"), hit_2=("hit_2pct", "mean"),
        bias_end=("end_err_pct", "mean")).reset_index()
    agg["end_dir"] *= 100
    agg["hit_2"] *= 100
    agg["horizon"] = h
    reg_rows.append(agg)
    print(agg.round(2).to_string(index=False), flush=True)
reg = pd.concat(reg_rows, ignore_index=True)
reg.to_csv(OUT / "overlay_by_regime.csv", index=False)

# ------------------------------------------------------------------ charts
plot_variants = ["baseline", "drift_only", "flat_only",
                 "blend_drift_0.25", "blend_drift_gated_0.1", "stack_ridge"]

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, h in zip(axes, [21, 63]):
    sub = ev[ev.horizon == h]
    sub = sub[sub.variant.isin(plot_variants)].sort_values("median_mape", ascending=False)
    ypos = np.arange(len(sub))
    colors = ["#7f8c8d" if v == "baseline" else "#c0392b" for v in sub.variant]
    ax.barh(ypos, sub.median_mape.to_numpy(), color=colors)
    for y, m in zip(ypos, sub.median_mape.to_numpy()):
        ax.text(m + 0.05, y, f"{m:.2f}", va="center", fontsize=8)
    ax.set_yticks(ypos, sub.variant.to_numpy())
    ax.set_title(f"{h}-day horizon (eval 2018-2026)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Median path MAPE (%)")
    ax.grid(axis="x", alpha=0.25)
fig.suptitle("Kronos-base with indicator overlays — lower is better", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "overlay_variants.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Example paths: largest bull-regime underprediction vs a neutral baseline hit
examples = []
for h in [21]:
    sub = meta[(meta.h == h) & (meta.dev == False)]
    bull = sub[sub.trend_regime == "bull"].copy()
    bull["miss"] = bull.actual_end / bull.pred_end_base - 1
    examples.append(("Bull regime — baseline faded the rally",
                     bull.sort_values("miss").iloc[-1]))
    neutral = sub[sub.trend_regime == "neutral"].copy()
    neutral["abs_miss"] = (neutral.actual_end / neutral.pred_end_base - 1).abs()
    examples.append(("Neutral regime — baseline was already close",
                     neutral.sort_values("abs_miss").iloc[0]))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, (title, ex) in zip(axes, examples):
    pred = pred_mat.loc[ex.forecast_id].dropna().to_numpy()
    actual = actual_mat.loc[ex.forecast_id].dropna().to_numpy()
    oc = ex.origin_close
    adj = pred if ex.trend_regime == "neutral" else blend_drift(pred, oc, 0.1, ex.ret252)
    steps = np.arange(1, len(pred) + 1)
    ax.plot(steps, actual, color="black", linewidth=2, label="Actual")
    ax.plot(steps, pred, color="#7f8c8d", linewidth=2, label="Kronos-base")
    ax.plot(steps, adj, color="#c0392b", linewidth=2, label="Gated 10% model / 90% drift")
    ax.set_title(f"{title}\norigin {ex.origin_date.date()}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trading days ahead")
    ax.set_ylabel("Index level")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "overlay_examples.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved results and charts to {OUT.resolve()}", flush=True)
