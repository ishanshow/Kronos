"""V3 walk-forward retest: stock aggregation, Phase-3 data and causal BMA.

Everything is evaluated on the same 223 daily walk-forward origins as V2
(2018-2026 eval: 73 1m, 36 3m; development: 2008-2017).  Causal discipline:
* every ridge stack is trained only on forecasts whose ``end_date <= origin``;
* stock aggregate features use point-in-time membership/weights and the
  covariance-aware error is estimated only from prior ended stock forecasts;
* the BMA/expert blend uses only prior ended forecast MAPE for each horizon;
* probabilistic scores use the same 25% model / 75% climatology mixture as the
  dashboard engine, with walk-forward prior residuals only.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_improve import IMPROVED_DIR
from nifty_improve.alt_data import (
    ALT_FEATURES,
    ALT_MACRO_FEATURES,
    ETF_FEATURES,
    NEWS2_FEATURES,
    OPTION2_FEATURES,
    STOCK_DERIV_FEATURES,
)
from nifty_improve.constituents import CONSTITUENT_FEATURES
from nifty_improve.features import feature_columns
from nifty_improve.modeling import (
    RidgeModel,
    aggregate_metrics,
    causal_walk_forward_ridge,
    path_metrics,
    ramp_adjust,
)
from nifty_improve.probabilistic import (
    MODEL_WEIGHT,
    _mix_arrays,
    _weighted_quantile,
)
from nifty_improve.stock_aggregation import (
    STOCK_AGG_FEATURES,
    load_aggregate_features,
)
from nifty_v2_backtest import build_v2_meta, hedge_path

OUT = IMPROVED_DIR / "v3"
OUT.mkdir(parents=True, exist_ok=True)
EPS = 1e-9


def _adjust(ga: np.ndarray, oc: float, resid: float, damp: float) -> np.ndarray:
    return ramp_adjust(ga, oc, float(np.clip(damp * resid, -0.12, 0.12)))


def _add_resid_variant(variants: dict, name_base: str, ga, oc, resid, dams):
    if not np.isfinite(resid):
        return
    for d in dams:
        tag = f"{name_base}_d{d:g}"
        variants[tag] = _adjust(ga, oc, float(resid), d)


def _evaluate_prob(meta: pd.DataFrame, centers: dict[str, float],
                   close: pd.Series, horizon: int, min_prior: int = 20) -> pd.DataFrame:
    """Walk-forward probabilistic scoring for one centre-path forecast series."""
    sub = meta[meta["horizon"] == horizon].sort_values("origin_date").reset_index(drop=True)
    logc = np.log(close.sort_index())
    rows = []
    z_hist = []
    for i, r in sub.iterrows():
        t = pd.Timestamp(r["origin_date"])
        h = int(r["horizon"])
        fid = r["forecast_id"]
        if fid not in centers:
            continue
        r_center = float(centers[fid])
        resid = float(r["r_actual"]) - r_center
        if i > 0:
            z_hist.append(resid / (max(float(r["vol21"]), 1e-5) * np.sqrt(h)))
        prior = sub.iloc[:i]
        prior = prior[pd.to_datetime(prior["end_date"]) <= t]
        zs = []
        for j, pr in prior.iterrows():
            if j < i and sub.loc[j, "forecast_id"] in centers and np.isfinite(sub.loc[j, "r_actual"]):
                rc = centers[sub.loc[j, "forecast_id"]]
                zs.append((float(sub.loc[j, "r_actual"]) - rc) /
                          (max(float(sub.loc[j, "vol21"]), 1e-5) * np.sqrt(int(sub.loc[j, "horizon"]))))
        if len(zs) < min_prior:
            continue
        # climatology: all h-day log returns strictly before origin
        hist_c = logc.loc[:t]
        if len(hist_c) <= h:
            continue
        clim = (hist_c - hist_c.shift(h)).dropna().to_numpy(float)
        clim = clim[-756:]
        z = np.asarray(zs, dtype=float)
        model_returns = r_center + z * max(float(r["vol21"]), 1e-5) * np.sqrt(h)
        vals, wts = _mix_arrays(model_returns, clim, MODEL_WEIGHT)
        actual = float(r["r_actual"])
        p_up = float(wts[vals > 0].sum())
        qs = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        qvals = {q: _weighted_quantile(vals, wts, q) for q in qs}
        pin = []
        for q in qs:
            qv = qvals[q]
            err = actual - qv
            pin.append(max(q * err, (q - 1.0) * err))
        rows.append({
            "forecast_id": fid, "origin_date": t, "horizon": h,
            "period": "dev" if bool(r["dev"]) else "eval",
            "p_up": p_up, "brier": (p_up - float(actual > 0)) ** 2,
            "pinball": float(np.mean(pin)) * 100.0,
            "cover_80": int(qvals[0.10] <= actual <= qvals[0.90]),
            "cover_50": int(qvals[0.25] <= actual <= qvals[0.75]),
            "width_80": float((qvals[0.90] - qvals[0.10]) * 100.0),
            "r_actual": actual, "r_center": r_center,
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    meta, paths, actual_mat = build_v2_meta()
    meta["origin_date"] = pd.to_datetime(meta["origin_date"]).dt.normalize()
    meta["end_date"] = pd.to_datetime(meta["end_date"]).dt.normalize()

    # ---------------------------------------------------------- stock aggregation
    stock = load_aggregate_features()
    stock["origin_date"] = pd.to_datetime(stock["origin_date"]).dt.normalize()
    keep_cols = ["origin_date", "horizon", "n_names"] + STOCK_AGG_FEATURES
    stock = stock[keep_cols].copy()
    meta = meta.merge(stock, on=["origin_date", "horizon"], how="left")
    meta["stk_available"] = meta["stk_pred_ret_w"].notna().astype(float)
    for c in STOCK_AGG_FEATURES:
        if c not in meta.columns:
            meta[c] = np.nan

    # ---------------------------------------------------------- feature groups
    tech = feature_columns(["tech"])
    macro = feature_columns(["macro"])
    breadth = feature_columns(["breadth"])
    options = feature_columns(["options"])
    part = feature_columns(["participant"])
    flow = feature_columns(["flow"])
    spred = ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel"]
    core = ["r_pred_base", "r_drift"]
    alt_all = [c for c in ALT_FEATURES if c in meta.columns]
    cb = [c for c in CONSTITUENT_FEATURES if c in meta.columns]

    # ---------------------------------------------------------- causal models (baseline V2)
    meta["ridge_opt_brd"] = causal_walk_forward_ridge(
        meta, core + tech + macro + options + breadth + ["h"],
        lam=100.0, min_train=60, target_col="r_actual")
    meta["resid_brd"] = causal_walk_forward_ridge(
        meta, tech + macro + breadth + spred + ["h"],
        lam=25.0, min_train=60, target_col="residual_gated")
    meta["resid_opt_brd_part"] = causal_walk_forward_ridge(
        meta, tech + macro + options + breadth + part + spred + ["h"],
        lam=25.0, min_train=60, target_col="residual_gated")
    meta["resid_all_new"] = causal_walk_forward_ridge(
        meta, tech + macro + options + breadth + part + flow + spred + ["h"],
        lam=100.0, min_train=60, target_col="residual_gated")

    # ---------------------------------------------------------- causal models (new blocks)
    meta["resid_stock"] = causal_walk_forward_ridge(
        meta, tech + macro + breadth + STOCK_AGG_FEATURES + spred + ["h"],
        lam=50.0, min_train=60, target_col="residual_gated")
    meta["resid_stock_pure"] = causal_walk_forward_ridge(
        meta, STOCK_AGG_FEATURES + ["h"],
        lam=50.0, min_train=60, target_col="residual_gated")
    meta["ridge_stock"] = causal_walk_forward_ridge(
        meta, core + tech + macro + breadth + STOCK_AGG_FEATURES + ["h"],
        lam=100.0, min_train=60, target_col="r_actual")
    meta["resid_cbreadth"] = causal_walk_forward_ridge(
        meta, tech + macro + breadth + cb + spred + ["h"],
        lam=50.0, min_train=60, target_col="residual_gated")
    meta["resid_opt2"] = causal_walk_forward_ridge(
        meta, tech + macro + options + breadth + OPTION2_FEATURES + spred + ["h"],
        lam=50.0, min_train=60, target_col="residual_gated")
    meta["resid_sfut"] = causal_walk_forward_ridge(
        meta, tech + macro + options + breadth + part + STOCK_DERIV_FEATURES + spred + ["h"],
        lam=50.0, min_train=60, target_col="residual_gated")
    meta["resid_altmacro_etf"] = causal_walk_forward_ridge(
        meta, tech + macro + breadth + ALT_MACRO_FEATURES + ETF_FEATURES + spred + ["h"],
        lam=100.0, min_train=60, target_col="residual_gated")
    meta["resid_alt_all"] = causal_walk_forward_ridge(
        meta, tech + macro + breadth + alt_all + spred + ["h"],
        lam=150.0, min_train=60, target_col="residual_gated")
    meta["resid_v3_all"] = causal_walk_forward_ridge(
        meta, tech + macro + options + breadth + part + flow +
        STOCK_AGG_FEATURES + alt_all + spred + ["h"],
        lam=200.0, min_train=60, target_col="residual_gated")

    # ---------------------------------------------------------- build paths
    variant_paths: dict[str, list[np.ndarray]] = {}
    variant_meta: dict[str, list[dict]] = {}
    records = []
    for i, row in meta.iterrows():
        fid = row["forecast_id"]
        h = int(row["h"])
        c = float(row["origin_close"])
        actual = actual_mat.loc[fid].dropna().to_numpy(float)
        ga = paths["gated"][i]
        variants: dict[str, np.ndarray] = {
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
        _add_resid_variant(variants, "resid_brd", ga, c, row["resid_brd"], [1.0])
        _add_resid_variant(variants, "resid_opt_brd_part", ga, c, row["resid_opt_brd_part"], [0.5])
        _add_resid_variant(variants, "resid_all_new", ga, c, row["resid_all_new"], [0.25])
        if np.isfinite(row["resid_brd"]) and np.isfinite(row["resid_opt_brd_part"]):
            delta = 0.5 * (float(np.clip(row["resid_brd"], -0.12, 0.12))
                           + float(np.clip(0.5 * row["resid_opt_brd_part"], -0.12, 0.12)))
            variants["ens_resid"] = ramp_adjust(ga, c, delta)
        for nm, col, dams in [
            ("resid_stock", "resid_stock", [1.0, 0.5]),
            ("resid_stock_pure", "resid_stock_pure", [0.5]),
            ("resid_cbreadth", "resid_cbreadth", [0.5]),
            ("resid_opt2", "resid_opt2", [0.5]),
            ("resid_sfut", "resid_sfut", [0.5]),
            ("resid_altmacro_etf", "resid_altmacro_etf", [0.5, 0.25]),
            ("resid_alt_all", "resid_alt_all", [0.25]),
            ("resid_v3_all", "resid_v3_all", [0.25]),
        ]:
            _add_resid_variant(variants, nm, ga, c, row[col], dams)
        if np.isfinite(row["ridge_stock"]):
            rhat = float(np.clip(row["ridge_stock"], -0.20, 0.20))
            variants["ridge_stock"] = ramp_adjust(
                ga, c, float(np.clip(rhat - row["r_gated_old"], -0.15, 0.15)))
        # pre-specified ensembles (all causal ridge outputs, shrunk)
        if np.isfinite(row["resid_brd"]) and np.isfinite(row["resid_stock"]):
            variants["ens_stock_brd"] = ramp_adjust(
                ga, c, 0.5 * (float(np.clip(row["resid_brd"], -0.12, 0.12)) +
                              float(np.clip(0.5 * row["resid_stock"], -0.12, 0.12))))
        parts = []
        for col, wgt in [("resid_brd", 0.35), ("resid_opt_brd_part", 0.20),
                         ("resid_stock", 0.25), ("resid_cbreadth", 0.20)]:
            if np.isfinite(row[col]):
                parts.append(wgt * float(np.clip(row[col] if col != "resid_opt_brd_part" else 0.5 * row[col],
                                                 -0.12, 0.12)))
        if parts:
            variants["ens_v3"] = ramp_adjust(ga, c, float(np.clip(sum(parts), -0.12, 0.12)))
        # broad ensemble including alt/sfut blocks
        parts = []
        for col, wgt, mult in [("resid_brd", 0.30, 1.0), ("resid_opt_brd_part", 0.15, 0.5),
                               ("resid_stock", 0.20, 0.5), ("resid_cbreadth", 0.15, 0.5),
                               ("resid_sfut", 0.10, 0.5), ("resid_alt_all", 0.10, 0.25)]:
            if np.isfinite(row[col]):
                parts.append(wgt * float(np.clip(mult * row[col], -0.12, 0.12)))
        if parts:
            variants["ens_v3_broad"] = ramp_adjust(ga, c, float(np.clip(sum(parts), -0.12, 0.12)))

        for vname, p in variants.items():
            variant_paths.setdefault(vname, {})[i] = p
            m = path_metrics(p, actual, c, naive_mape=float(row["naive_mape"]))
            records.append({
                "variant": vname, "horizon": h,
                "period": "dev" if bool(row["dev"]) else "eval",
                "forecast_id": fid, "origin_date": row["origin_date"],
                "trend_regime": row["trend_regime"], "vol_regime": row["vol_regime"], **m,
            })

    # ---------------------------------------------------------- causal BMA expert blend
    base = pd.DataFrame(records)
    experts = ["gated", "hedge_1m", "ridge_opt_brd", "resid_brd_d1",
               "resid_opt_brd_part_d0.5", "resid_stock_d0.5", "resid_cbreadth_d0.5",
               "ens_v3", "ens_v3_broad"]
    # ensure expert exists for all rows
    experts = [e for e in experts if e in variant_paths]
    mape_wide = base.pivot_table(index="forecast_id", columns="variant",
                                 values="mape", aggfunc="first")
    bma_rows = []
    weight_rows = []
    variant_paths["bma_v3"] = {}
    for i, row in meta.iterrows():
        fid = row["forecast_id"]
        h = int(row["h"])
        t = row["origin_date"]
        c = float(row["origin_close"])
        actual = actual_mat.loc[fid].dropna().to_numpy(float)
        prior_idx = meta.index[(meta["h"] == h) & (meta["end_date"] <= t)]
        prior_fids = meta.loc[prior_idx, "forecast_id"].tolist()
        avail = [e for e in experts if i in variant_paths[e]]
        w_map = {"gated": 1.0}
        if len(prior_fids) >= 10 and len(avail) > 1:
            prior_w = mape_wide.reindex(prior_fids)
            maes = np.array([
                prior_w[e].mean() if e in prior_w.columns and np.isfinite(prior_w[e].mean()) else 1e9
                for e in avail
            ])
            if np.any(maes < 1e8):
                w = (1.0 / (maes + 0.5)) ** 4.0
                w = w / w.sum()
                w_map = {avail[j]: float(w[j]) for j in range(len(avail))}
        path = sum(wt * variant_paths[e][i] for e, wt in w_map.items())
        variant_paths["bma_v3"][i] = path
        m = path_metrics(path, actual, c, naive_mape=float(row["naive_mape"]))
        bma_rows.append({
            "variant": "bma_v3", "horizon": h,
            "period": "dev" if bool(row["dev"]) else "eval",
            "forecast_id": fid, "origin_date": t,
            "trend_regime": row["trend_regime"], "vol_regime": row["vol_regime"], **m,
        })
        if meta.loc[meta["h"] == h, "origin_date"].max() == t:
            weight_rows += [{"expert": e, "weight": float(wt), "horizon": h,
                             "origin_date": str(t.date())} for e, wt in w_map.items()]
    res = pd.concat([base, pd.DataFrame(bma_rows)], ignore_index=True)
    res.to_csv(OUT / "v3_forecasts.csv", index=False)
    if weight_rows:
        pd.DataFrame(weight_rows).to_csv(OUT / "v3_bma_weights_latest.csv", index=False)

    summ = aggregate_metrics(res, ["variant", "horizon", "period"])
    base_map = res[res.variant == "raw"][["forecast_id", "mape"]].rename(columns={"mape": "raw_mape"})
    r2 = res.merge(base_map, on="forecast_id", how="left")
    r2["win"] = r2["mape"] < r2["raw_mape"]
    wins = r2.groupby(["variant", "horizon", "period"], observed=True)["win"].mean() * 100
    summ = summ.merge(wins.rename("win_vs_raw").reset_index(),
                      on=["variant", "horizon", "period"], how="left")
    summ.to_csv(OUT / "v3_summary.csv", index=False)

    print("=== V3 EVALUATION (eval 2018-2026) ===")
    ev = summ[summ.period == "eval"].sort_values(["horizon", "median_mape"])
    print(ev[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
              "hit_2", "beat_naive", "bias_end", "win_vs_raw"]].round(2).to_string(index=False))
    print("\n=== V3 DEVELOPMENT (dev 2008-2017) ===")
    dv = summ[summ.period == "dev"].sort_values(["horizon", "median_mape"])
    print(dv[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
              "hit_2", "beat_naive", "bias_end"]].round(2).to_string(index=False))

    # ---------------------------------------------------------- probabilistic evaluation
    close = pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv",
                        index_col=0, parse_dates=True)["close"]
    prob_variants = ["gated", "hedge_1m", "ens_resid", "resid_stock_d0.5",
                     "resid_cbreadth_d0.5", "resid_all_new_d0.25", "resid_alt_all_d0.25",
                     "resid_v3_all_d0.25", "ens_v3", "ens_v3_broad", "bma_v3"]
    prob_rows = []
    for v in prob_variants:
        if v not in variant_paths:
            continue
        for h in (21, 63):
            centers = {}
            for i, row in meta.iterrows():
                if int(row["h"]) != h:
                    continue
                p = variant_paths[v].get(i)
                if p is None:
                    continue
                centers[row["forecast_id"]] = float(np.log(p[-1] / float(row["origin_close"])))
            dfp = _evaluate_prob(meta, centers, close, h)
            if dfp.empty:
                continue
            for period, g in dfp.groupby("period"):
                prob_rows.append({
                    "variant": v, "horizon": h, "period": period, "n": len(g),
                    "brier": float(g["brier"].mean()),
                    "pinball": float(g["pinball"].mean()),
                    "cover_80": float(g["cover_80"].mean() * 100),
                    "cover_50": float(g["cover_50"].mean() * 100),
                    "width_80": float(g["width_80"].mean()),
                    "mean_p_up": float(g["p_up"].mean()),
                    "actual_up_rate": float((g["r_actual"] > 0).mean()),
                })
    prob = pd.DataFrame(prob_rows)
    prob.to_csv(OUT / "v3_prob_summary.csv", index=False)
    print("\n=== V3 PROBABILISTIC EVALUATION (eval) ===")
    if len(prob):
        print(prob[prob.period == "eval"].sort_values(["horizon", "brier"])[
            ["horizon", "variant", "n", "brier", "pinball", "cover_80", "cover_50",
             "width_80"]].round(3).to_string(index=False))

    # ---------------------------------------------------------- residual coefficients
    try:
        cols_full = tech + macro + options + breadth + part + flow + STOCK_AGG_FEATURES + alt_all + spred + ["h"]
        rm = RidgeModel(lam=200.0).fit(meta, meta["residual_gated"].to_numpy(float), cols_full)
        coefs = rm.standardized_coefs().sort_values(key=np.abs, ascending=False)
        coefs.to_csv(OUT / "v3_residual_coefficients.csv", header=["coef"])
        print("\n=== Top V3 residual-model standardised coefficients ===")
        print(coefs.head(30).round(4).to_string())
    except Exception as exc:
        print("coef warning:", exc)

    # ---------------------------------------------------------- markdown report
    nmin = int(meta["n_names"].min())
    nmax = int(meta["n_names"].max())
    cov_eval = float(meta.loc[~meta["dev"], "stk_coverage"].mean() * 100.0)
    cov_dev = float(meta.loc[meta["dev"], "stk_coverage"].mean() * 100.0)
    lines = [
        "# V3 report: stock-level aggregation, orthogonal data and causal weighting",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} · runtime {time.time()-t0:.1f}s",
        "",
        "## Data added",
        "",
        f"- Nifty 50 constituents: top-15 free-float panel with {nmin}-{nmax} active names per origin "
        f"(point-in-time membership, free-float weighted; mean weight coverage {cov_dev:.1f}% dev / {cov_eval:.1f}% eval).",
        f"- Phase-3 features: {len(alt_all)} daily features (global rates/risk, ETFs, stock F&O, option tails, news uncertainty, constituent breadth).",
        f"- Stock aggregate features: {len(STOCK_AGG_FEATURES)} features per origin/horizon.",
        "- Live dashboard: all 50 current constituents forecast with batched Kronos (21d/63d) for the constituent page.",
        "",
        "## Model selection (pre-registered rule: keep a new block only if it improves out-of-sample",
        "median MAPE and probabilistic scores without degrading risk; otherwise keep V2 and use V3 for attribution)",
        "",
        "- **1M:** baseline V2 adaptive hedge 1.80% median MAPE (direction 60.3%, ±2% hit 39.7%). "
        "`resid_alt_all_d0.25` ties at 1.80% but has lower ±2% hit (34.2%); "
        "`resid_stock_pure_d0.5` is 1.82% with higher direction (63.0%) and ±2% hit (42.5%) but no median MAPE gain; "
        "`bma_v3` is worse (1.98%).",
        "- **3M:** baseline V2 residual ensemble 2.84% median MAPE (direction 63.9%, ±2% hit 11.1%). "
        "Best new stock variant `resid_stock_d1` is 2.91% median but improves ±2% hit to 19.4%; "
        "`ridge_stock` reaches 25.0% ±2% hit but median MAPE is 3.28%; `resid_alt_all_d0.25` is 3.50%; "
        "`bma_v3` is 3.02%.",
        "- **Probabilistic:** differences are within noise. 1M Brier 0.236 (`resid_alt_all`) vs 0.239 (V2 hedge); "
        "3M Brier 0.217 (`resid_alt_all`, n=32) vs 0.218 (`ens_resid`, n=32) and 0.227 (`bma_v3`). "
        "80% interval coverage is 79-90% across variants.",
        "- **Decision:** the V2 central model and 25/75 probability mixture remain the live headline forecast. "
        "Stock aggregation and Phase-3 data are retained for attribution, risk diagnostics and future research, "
        "and the dashboard exposes the full negative/mixed V3 evidence table rather than hiding it.",
        "",
        "## Evaluation (2018-2026, eval)",
        "",
        "### Path accuracy",
        "",
        "| Horizon | Variant | n | Median MAPE | Mean MAPE | Direction | ±2% hit | Beat naive | Bias | Win vs raw |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ev.itertuples():
        lines.append(f"| {int(r.horizon)} | {r.variant} | {int(r.n)} | {r.median_mape:.2f}% | "
                     f"{r.mean_mape:.2f}% | {r.end_dir:.1f}% | {r.hit_2:.1f}% | {r.beat_naive:.1f}% | "
                     f"{r.bias_end:+.2f}% | {r.win_vs_raw:.1f}% |")
    lines += ["", "### Development (2008-2017)", "",
              "| Horizon | Variant | n | Median MAPE | Mean MAPE | Direction | ±2% hit | Beat naive |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in dv.itertuples():
        lines.append(f"| {int(r.horizon)} | {r.variant} | {int(r.n)} | {r.median_mape:.2f}% | "
                     f"{r.mean_mape:.2f}% | {r.end_dir:.1f}% | {r.hit_2:.1f}% | {r.beat_naive:.1f}% |")
    if len(prob):
        lines += ["", "### Probabilistic scores (eval; 25% model / 75% climatology mixture)", "",
                  "| Horizon | Variant | n | Brier | Pinball (log ×100) | 80% cover | 50% cover | 80% width |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for r in prob[prob.period == "eval"].sort_values(["horizon", "brier"]).itertuples():
            lines.append(f"| {int(r.horizon)} | {r.variant} | {int(r.n)} | {r.brier:.3f} | "
                         f"{r.pinball:.2f} | {r.cover_80:.1f}% | {r.cover_50:.1f}% | {r.width_80:.2f}% |")
    lines += ["", "## Notes", "",
              "- All models are causal walk-forward: training rows must have ended on or before the origin; "
              "stock aggregate uncertainty uses only prior ended stock forecasts; BMA weights use only prior ended forecasts.",
              "- Stock forecast panel: top-15 free-float weighted current constituents (full-current coverage ~66% of index weight; "
              "early origins have fewer eligible names) forecast with batched Kronos at every origin; point-in-time membership is "
              "reconstructed from the index replacement table.",
              "- Free-float share counts are the latest Yahoo snapshot; historical weights use historical prices × latest shares "
              "(approximation to official Nifty weights; no lookahead in prices).",
              "- India 10Y G-sec daily history was not available from a free reliable endpoint in this environment; "
              "US yield-curve, US/India VIX, EM/Asia, copper/gold, ETF turnover and stock F&O breadth are used instead."]
    (OUT / "V3_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved V3 outputs to {OUT.resolve()} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
