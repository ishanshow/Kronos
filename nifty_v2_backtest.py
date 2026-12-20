"""V2 walk-forward evaluation with options, participant OI, flows and breadth.

Retests the same 223 daily 1m/3m origins as the original overlay study using:
* NSE F&O option-chain / futures features (PCR, ATM IV, skew, term, max pain,
  OI walls, basis/OI changes)
* participant-wise FII/DII/Pro/Client index futures & options positioning
* NSDL daily FPI flows + 2026 FII/DII cash flows
* Nifty 50 constituent breadth and midcap relative strength
* an adaptive online expert hedge for 1m
* causal residual/ridge ensembles for 3m
* conditional (vol-scaled and regime-conditioned) conformal bands

Outputs go to nifty_analysis/improved/v2/.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nifty_improve import IMPROVED_DIR
from nifty_improve.features import feature_columns
from nifty_improve.modeling import (
    RidgeModel,
    aggregate_metrics,
    blend_drift,
    causal_walk_forward_ridge,
    drift_path,
    path_metrics,
    ramp_adjust,
)

OUT = IMPROVED_DIR / "v2"
OUT.mkdir(parents=True, exist_ok=True)
EPS = 1e-9


def build_v2_meta():
    import nifty_improve_backtest as bt
    meta = bt.build_meta().dropna(subset=["r_pred_new"]).reset_index(drop=True)
    bp = pd.read_csv("nifty_analysis/overlay/paths.csv", parse_dates=["origin_date", "date"])
    pred_old = bp.pivot(index="forecast_id", columns="step", values="pred_base")
    actual_mat = bp.pivot(index="forecast_id", columns="step", values="actual")
    oc = meta["origin_close"].to_numpy(float)
    mu = meta["ret252"].to_numpy(float)
    neutral = (meta["trend_dist"].abs() <= 0.02).to_numpy()
    meta["r_drift"] = mu * meta["h"]
    meta["r_raw"] = meta["r_pred_base"]

    names = ["raw", "gated", "drift", "flat"]
    paths = {k: [] for k in names}
    mape_exp = {k: [] for k in names}
    r_gated = []
    for i, row in meta.iterrows():
        fid = row["forecast_id"]
        h = int(row["h"])
        c = oc[i]
        old = pred_old.loc[fid].dropna().to_numpy(float)
        dr = drift_path(c, mu[i], h)
        fl = np.full(h, c)
        ga = old if neutral[i] else blend_drift(old, c, 0.1, mu[i])
        cur = {"raw": old, "gated": ga, "drift": dr, "flat": fl}
        actual = actual_mat.loc[fid].dropna().to_numpy(float)
        for k, p in cur.items():
            paths[k].append(p)
            mape_exp[k].append(float(np.mean(np.abs(p / actual - 1.0)) * 100.0))
        r_gated.append(float(np.log(ga[-1] / c)))
    for k in names:
        meta[f"exp_mape_{k}"] = mape_exp[k]
    meta["r_gated_old"] = r_gated
    meta["residual_gated"] = meta["r_actual"] - meta["r_gated_old"]
    return meta, paths, actual_mat


def hedge_path(row_idx, meta, paths, K=20, power=4.0, neutral_raw=True):
    names = ["raw", "gated", "drift", "flat"]
    row = meta.iloc[row_idx]
    t = pd.Timestamp(row["origin_date"])
    if neutral_raw and abs(row["trend_dist"]) <= 0.02:
        return paths["raw"][row_idx]
    end = pd.to_datetime(meta["end_date"])
    h = row["h"]
    mask = (end <= t) & (meta["h"] == h)
    tr = meta.index[mask][-K:]
    if len(tr) == 0:
        return paths["gated"][row_idx]
    maes = np.array([meta.loc[tr, f"exp_mape_{k}"].mean() for k in names])
    w = (1.0 / (maes + 0.5)) ** power
    w = w / w.sum()
    return sum(w[j] * paths[names[j]][row_idx] for j in range(len(names)))


def main():
    t0 = time.time()
    meta, paths, actual_mat = build_v2_meta()
    tech = feature_columns(["tech"])
    macro = feature_columns(["macro"])
    sector = feature_columns(["sector"])
    news = feature_columns(["news"])
    breadth = feature_columns(["breadth"])
    options = feature_columns(["options"])
    part = feature_columns(["participant"])
    flow = feature_columns(["flow"])
    spred = ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel"]
    core = ["r_pred_base", "r_drift"]

    # ------------------------------------------------------------ causal models
    ridge_cols = core + tech + macro + options + breadth + ["h"]
    meta["ridge_opt_brd"] = causal_walk_forward_ridge(
        meta, ridge_cols, lam=100.0, min_train=60, target_col="r_actual")

    resid_brd_cols = tech + macro + breadth + spred + ["h"]
    meta["resid_brd"] = causal_walk_forward_ridge(
        meta, resid_brd_cols, lam=25.0, min_train=60, target_col="residual_gated")

    resid_opt_cols = tech + macro + options + breadth + part + spred + ["h"]
    meta["resid_opt_brd_part"] = causal_walk_forward_ridge(
        meta, resid_opt_cols, lam=25.0, min_train=60, target_col="residual_gated")

    resid_all_cols = tech + macro + options + breadth + part + flow + spred + ["h"]
    meta["resid_all_new"] = causal_walk_forward_ridge(
        meta, resid_all_cols, lam=100.0, min_train=60, target_col="residual_gated")

    # ------------------------------------------------------------ build paths & metrics
    records = []
    band_rows = []
    for i, row in meta.iterrows():
        fid = row["forecast_id"]
        h = int(row["h"])
        c = float(row["origin_close"])
        actual = actual_mat.loc[fid].dropna().to_numpy(float)
        ga = paths["gated"][i]
        steps = np.arange(1, h + 1, dtype=float)
        ramp = steps / h

        variants = {
            "raw": paths["raw"][i],
            "gated": ga,
            "drift": paths["drift"][i],
            "flat": paths["flat"][i],
            "hedge_1m": hedge_path(i, meta, paths, K=20, power=4.0, neutral_raw=True),
        }
        if np.isfinite(row["ridge_opt_brd"]):
            rhat = float(np.clip(row["ridge_opt_brd"], -0.20, 0.20))
            variants["ridge_opt_brd"] = ramp_adjust(
                ga, c, float(np.clip(rhat - row["r_gated_old"], -0.15, 0.15)))
        if np.isfinite(row["resid_brd"]):
            variants["resid_brd_d1"] = ramp_adjust(
                ga, c, float(np.clip(1.0 * row["resid_brd"], -0.12, 0.12)))
        if np.isfinite(row["resid_opt_brd_part"]):
            variants["resid_opt_brd_part_d0.5"] = ramp_adjust(
                ga, c, float(np.clip(0.5 * row["resid_opt_brd_part"], -0.12, 0.12)))
        if np.isfinite(row["resid_all_new"]):
            variants["resid_all_new_d0.25"] = ramp_adjust(
                ga, c, float(np.clip(0.25 * row["resid_all_new"], -0.12, 0.12)))
        if np.isfinite(row["resid_brd"]) and np.isfinite(row["resid_opt_brd_part"]):
            delta = 0.5 * (float(np.clip(row["resid_brd"], -0.12, 0.12))
                           + float(np.clip(0.5 * row["resid_opt_brd_part"], -0.12, 0.12)))
            variants["ens_resid"] = ramp_adjust(ga, c, delta)
        if np.isfinite(row["resid_brd"]) and np.isfinite(row["ridge_opt_brd"]):
            rhat = float(np.clip(row["ridge_opt_brd"], -0.20, 0.20))
            d1 = 0.5 * (float(np.clip(row["resid_brd"], -0.12, 0.12))
                        + float(np.clip(0.5 * row["resid_opt_brd_part"], -0.12, 0.12))) \
                if np.isfinite(row["resid_opt_brd_part"]) else float(np.clip(row["resid_brd"], -0.12, 0.12))
            d2 = float(np.clip(rhat - row["r_gated_old"], -0.15, 0.15))
            variants["ens_resid_ridge"] = ramp_adjust(ga, c, 0.5 * (d1 + d2))

        for vname, p in variants.items():
            m = path_metrics(p, actual, c, naive_mape=float(row["naive_mape"]))
            records.append({
                "variant": vname, "horizon": h, "period": "dev" if row["dev"] else "eval",
                "forecast_id": fid, "origin_date": row["origin_date"],
                "trend_regime": row["trend_regime"], "vol_regime": row["vol_regime"], **m,
            })

        # conditional conformal bands on top of gated path
        end = pd.to_datetime(meta["end_date"])
        prior = meta[(meta["h"] == h) & (end <= pd.Timestamp(row["origin_date"]))]
        prior = prior[prior["residual_gated"].notna()]
        if len(prior) >= 40:
            resid = prior["residual_gated"].to_numpy(float)
            q10, q90 = np.quantile(resid, [0.10, 0.90])
            # global
            lo = ga * np.exp(q10 * ramp)
            hi = ga * np.exp(q90 * ramp)
            # volatility-scaled
            sig_prior = np.maximum(prior["vol21"].to_numpy(float) * np.sqrt(h), 1e-5)
            z_resid = resid / sig_prior
            zq10, zq90 = np.quantile(z_resid, [0.10, 0.90])
            sig_cur = max(float(row["vol21"]) * np.sqrt(h), 1e-5)
            lo_v = ga * np.exp(zq10 * sig_cur * ramp)
            hi_v = ga * np.exp(zq90 * sig_cur * ramp)
            # regime-conditional
            same = prior[prior["trend_regime"] == row["trend_regime"]]
            if len(same) >= 25:
                rq10, rq90 = np.quantile(same["residual_gated"].to_numpy(float), [0.10, 0.90])
            else:
                rq10, rq90 = q10, q90
            lo_r = ga * np.exp(rq10 * ramp)
            hi_r = ga * np.exp(rq90 * ramp)
            band_rows.append({
                "forecast_id": fid, "period": "dev" if row["dev"] else "eval", "horizon": h,
                "origin_date": row["origin_date"], "n_prior": len(prior),
                "global_cover": float(np.mean((actual >= lo) & (actual <= hi))),
                "global_end": int(lo[-1] <= actual[-1] <= hi[-1]),
                "global_width": float((hi[-1] - lo[-1]) / c * 100),
                "vol_cover": float(np.mean((actual >= lo_v) & (actual <= hi_v))),
                "vol_end": int(lo_v[-1] <= actual[-1] <= hi_v[-1]),
                "vol_width": float((hi_v[-1] - lo_v[-1]) / c * 100),
                "regime_cover": float(np.mean((actual >= lo_r) & (actual <= hi_r))),
                "regime_end": int(lo_r[-1] <= actual[-1] <= hi_r[-1]),
                "regime_width": float((hi_r[-1] - lo_r[-1]) / c * 100),
            })

    res = pd.DataFrame(records)
    res.to_csv(OUT / "v2_forecasts.csv", index=False)
    summ = aggregate_metrics(res, ["variant", "horizon", "period"])
    # win rate vs raw
    base_map = res[res.variant == "raw"][["forecast_id", "mape"]].rename(columns={"mape": "raw_mape"})
    r2 = res.merge(base_map, on="forecast_id", how="left")
    r2["win"] = r2["mape"] < r2["raw_mape"]
    wins = r2.groupby(["variant", "horizon", "period"], observed=True)["win"].mean() * 100
    summ = summ.merge(wins.rename("win_vs_raw").reset_index(), on=["variant", "horizon", "period"], how="left")
    summ.to_csv(OUT / "v2_summary.csv", index=False)

    print("=== V2 EVALUATION 2018-2026 ===")
    ev = summ[summ.period == "eval"].sort_values(["horizon", "median_mape"])
    print(ev[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
              "hit_2", "beat_naive", "bias_end", "win_vs_raw"]].round(2).to_string(index=False))
    print("\n=== V2 DEVELOPMENT (comparable min-train rows) ===")
    dev = summ[summ.period == "dev"].sort_values(["horizon", "median_mape"])
    print(dev[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
               "hit_2", "beat_naive", "bias_end"]].round(2).to_string(index=False))

    # ------------------------------------------------------------ conditional bands
    if band_rows:
        b = pd.DataFrame(band_rows)
        b.to_csv(OUT / "v2_band_forecasts.csv", index=False)
        bs = b.groupby(["period", "horizon"]).agg(
            n=("forecast_id", "size"),
            global_path=("global_cover", "mean"), global_end=("global_end", "mean"),
            global_width=("global_width", "mean"),
            vol_path=("vol_cover", "mean"), vol_end=("vol_end", "mean"),
            vol_width=("vol_width", "mean"),
            regime_path=("regime_cover", "mean"), regime_end=("regime_end", "mean"),
            regime_width=("regime_width", "mean"),
        ).reset_index()
        for col in ["global_path", "global_end", "vol_path", "vol_end", "regime_path", "regime_end"]:
            bs[col] *= 100
        bs.to_csv(OUT / "v2_band_coverage.csv", index=False)
        print("\n=== Conditional 10-90% band coverage ===")
        print(bs.round(2).to_string(index=False))

    # ------------------------------------------------------------ coefficients
    cols_full = resid_all_cols
    last = meta[meta["resid_all_new"].notna()]
    if len(last) > 30:
        # standardize residual model coefficients on all rows for interpretation
        rm = RidgeModel(lam=100.0).fit(meta, meta["residual_gated"].to_numpy(float), cols_full)
        coefs = rm.standardized_coefs().sort_values(key=np.abs, ascending=False)
        coefs.to_csv(OUT / "v2_residual_coefficients.csv", header=["coef"])
        print("\n=== Top residual-model standardized coefficients (in-sample) ===")
        print(coefs.head(25).round(4).to_string())

    # ------------------------------------------------------------ chart
    plot_v = ["raw", "gated", "hedge_1m", "resid_brd_d1", "resid_opt_brd_part_d0.5",
              "ridge_opt_brd", "ens_resid", "ens_resid_ridge", "flat", "drift"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, h in zip(axes, [21, 63]):
        sub = ev[(ev.horizon == h) & (ev.variant.isin(plot_v))].sort_values("median_mape", ascending=False)
        y = np.arange(len(sub))
        colors = ["#7f8c8d" if v in ("raw", "gated", "flat", "drift") else
                  "#1f77b4" if "opt" in v or "ridge" in v else "#2ca02c"
                  for v in sub.variant]
        ax.barh(y, sub.median_mape.to_numpy(), color=colors)
        for yi, m, d in zip(y, sub.median_mape.to_numpy(), sub.end_dir.to_numpy()):
            ax.text(m + 0.04, yi, f"{m:.2f}% dir {d:.0f}%", va="center", fontsize=7.5)
        ax.set_yticks(y, sub.variant.to_numpy())
        ax.set_title(f"{h}-day horizon (eval 2018-2026)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Median path MAPE (%)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("V2 models with options, participant OI, flows and breadth", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "v2_variants.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved V2 outputs to {OUT.resolve()} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
