"""Evaluate data-enriched improvements over the original Nifty Kronos study.

Requires cached forecasts generated with ``nifty_improve.generate_forecasts``
and news features from ``nifty_news_sentiment.py``.  Compares, on the same 223
walk-forward daily-origin forecasts (149 one-month, 74 three-month):
  * raw Kronos-base (original overlay paths),
  * improved Kronos inputs (volume repair, median-of-samples, quantile bands),
  * regime-gated drift blends,
  * causal walk-forward ridge stacks using technical + macro + sector-index
    forecast + news features,
  * sector-index (Bank Nifty, Nifty IT) forecast accuracy.

Development period: origins before 2018.  Evaluation period: 2018 onwards.
All neural forecasts are cached under nifty_analysis/improved/forecasts/ by
``python -m nifty_improve.generate_forecasts``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nifty_improve import ANALYSIS_DIR, IMPROVED_DIR
from nifty_improve.features import (
    NEWS_FEATURES,
    build_feature_frame,
    feature_columns,
    load_market_bundle,
)
from nifty_improve.modeling import (
    RidgeModel,
    aggregate_metrics,
    blend_drift,
    causal_walk_forward_ridge,
    drift_path,
    path_metrics,
    ramp_adjust,
)

OVERLAY = ANALYSIS_DIR / "overlay"
BASE = ANALYSIS_DIR / "base_study"
FORECAST_DIR = IMPROVED_DIR / "forecasts"
IMPROVED_DIR.mkdir(parents=True, exist_ok=True)
DEV_END = pd.Timestamp("2018-01-01")
EPS = 1e-9


def _discover_forecast_meta(asset: str, preferred_tags: list[str]) -> tuple[str, pd.DataFrame]:
    for tag in preferred_tags:
        path = FORECAST_DIR / f"{asset}_{tag}_meta.csv"
        if path.exists():
            return tag, pd.read_csv(path, parse_dates=["origin_date"])
    raise FileNotFoundError(
        f"No cached forecasts for {asset}. Run:\n"
        f"  python -m nifty_improve.generate_forecasts --asset {asset} --tag {preferred_tags[0]}"
    )


def _load_paths(asset: str, tag: str) -> pd.DataFrame:
    return pd.read_csv(FORECAST_DIR / f"{asset}_{tag}_paths.csv",
                       parse_dates=["origin_date", "date"])


def _lookahead_walk_forward_ridge(meta: pd.DataFrame, cols: list[str],
                                  lam: float = 5.0, min_train: int = 80) -> pd.Series:
    """Reproduce the original expanding-window ridge (for diagnosis only).

    It trains on ``meta.iloc[:i]`` without checking whether training forecasts
    had actually ended by the current origin date, and also includes the 21d
    forecast from the same origin when scoring the 63d forecast.
    """
    preds = pd.Series(np.nan, index=meta.index, dtype=float)
    meta = meta.reset_index(drop=True)
    for i in range(len(meta)):
        if i < min_train:
            continue
        train = meta.iloc[:i]
        model = RidgeModel(lam=lam).fit(train, train["r_actual"].to_numpy(float), cols)
        preds.iloc[i] = float(model.predict(meta.iloc[[i]])[0])
    return preds


def build_meta() -> pd.DataFrame:
    overlay_meta = pd.read_csv(OVERLAY / "meta.csv", parse_dates=["origin_date"])
    base_meta = pd.read_csv(BASE / "forecasts.csv", parse_dates=["origin_date", "end_date"])
    base_meta = base_meta[(base_meta.timeframe == "daily") &
                          base_meta.horizon.isin(["1m (21d)", "3m (63d)"])]
    base_meta = base_meta[["origin_date", "horizon_bars", "end_date", "trend_regime",
                           "vol_regime", "mom_regime", "naive_mape", "mape"]].rename(
        columns={"horizon_bars": "horizon", "mape": "base_mape"})

    meta = overlay_meta.merge(base_meta, on=["origin_date", "horizon"], how="left")
    meta = meta.sort_values(["origin_date", "horizon"]).reset_index(drop=True)
    meta["forecast_id"] = (meta["origin_date"].dt.strftime("%Y-%m-%d") + "_"
                           + meta["horizon"].astype(str))

    bundle = load_market_bundle(extended=False)
    features = build_feature_frame(bundle)
    meta = meta.merge(features, left_on="origin_date", right_index=True, how="left")

    meta["h"] = meta["horizon"].astype(int)
    meta["sqrt_h"] = np.sqrt(meta["h"])
    meta["dev"] = meta["origin_date"] < DEV_END
    meta["r_actual"] = np.log(meta["actual_end"] / meta["origin_close"])
    meta["r_pred_base"] = np.log(meta["pred_end_base"] / meta["origin_close"])
    meta["ret252"] = meta["ret252"].fillna(0.0)
    # End return of the original regime-gated 10/90 overlay (path-level
    # equivalent computed from end points: 10% model + 90% drift in price space)
    drift_end = meta["origin_close"] * np.exp(meta["ret252"] * meta["h"])
    gated_end = np.where(meta["trend_dist"].abs() <= 0.02, meta["pred_end_base"],
                         0.1 * meta["pred_end_base"] + 0.9 * drift_end)
    meta["r_gated_old"] = np.log(gated_end / meta["origin_close"])
    meta["residual_gated"] = meta["r_actual"] - meta["r_gated_old"]

    # Improved Nifty path metadata
    nifty_tag, nifty_meta = _discover_forecast_meta(
        "nifty", ["med5_T10", "med3_T07"])
    nifty_meta = nifty_meta.rename(columns={
        "pred_end": "pred_end_new", "origin_close": "nifty_origin_close_new",
        "p10_end": "p10_end_new", "p50_end": "p50_end_new", "p90_end": "p90_end_new",
        "range_covers_end": "range_covers_end_new",
    })
    keep = ["forecast_id", "pred_end_new", "path_mape", "p10_end_new", "p50_end_new",
            "p90_end_new", "range_covers_end_new"]
    keep = [c for c in keep if c in nifty_meta.columns]
    meta = meta.merge(nifty_meta[keep], on="forecast_id", how="left")
    meta["r_pred_new"] = np.log(meta["pred_end_new"] / meta["origin_close"])

    # Sector predictions (Bank Nifty, Nifty IT)
    for asset, short in [("banknifty", "bank"), ("niftyit", "it")]:
        try:
            _, smeta = _discover_forecast_meta(asset, ["med3_T10", "med5_T10"])
        except FileNotFoundError:
            meta[f"r_pred_{short}"] = meta["r_pred_new"]
            continue
        smeta = smeta[["forecast_id", "origin_close", "pred_end", "path_mape",
                       "end_dir_hit"]].rename(columns={
            "origin_close": f"{short}_origin_close",
            "pred_end": f"{short}_pred_end",
            "path_mape": f"{short}_path_mape",
            "end_dir_hit": f"{short}_end_dir_hit",
        })
        meta = meta.merge(smeta, on="forecast_id", how="left")
        meta[f"r_pred_{short}"] = np.log(meta[f"{short}_pred_end"] / meta[f"{short}_origin_close"])
    meta["r_pred_bank_rel"] = meta["r_pred_bank"] - meta["r_pred_new"]
    meta["r_pred_it_rel"] = meta["r_pred_it"] - meta["r_pred_new"]
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam-full", type=float, default=10.0)
    parser.add_argument("--lam-legacy", type=float, default=5.0)
    parser.add_argument("--min-train", type=int, default=80)
    args = parser.parse_args()

    meta = build_meta()
    meta = meta.dropna(subset=["r_pred_new"]).reset_index(drop=True)
    print(f"Forecasts with improved paths: {len(meta)} "
          f"(dev={int(meta.dev.sum())}, eval={int((~meta.dev).sum())})")

    # Path matrices from original overlay and new cached forecasts
    base_paths = pd.read_csv(OVERLAY / "paths.csv", parse_dates=["origin_date", "date"])
    pred_old = base_paths.pivot(index="forecast_id", columns="step", values="pred_base")
    actual_mat = base_paths.pivot(index="forecast_id", columns="step", values="actual")

    nifty_tag, _ = _discover_forecast_meta("nifty", ["med5_T10", "med3_T07"])
    new_paths = _load_paths("nifty", nifty_tag)
    pred_new = new_paths.pivot(index="forecast_id", columns="step", values="pred")
    bands_mat = {}
    for col in ["p10", "p50", "p90"]:
        if col in new_paths.columns:
            bands_mat[col] = new_paths.pivot(index="forecast_id", columns="step", values=col)

    # T=0.7 1m-only variant for temperature comparison
    pred_t07 = None
    t07_path = FORECAST_DIR / "nifty_med3_T07_paths.csv"
    if t07_path.exists():
        t07 = pd.read_csv(t07_path, parse_dates=["origin_date", "date"])
        pred_t07 = t07.pivot(index="forecast_id", columns="step", values="pred")

    # ------------------------------------------------------------------ ridge features
    base_pred_feats = ["r_pred_base"]
    new_pred_feats = ["r_pred_new"]
    sector_pred_feats = ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel"]
    tech = feature_columns(["tech"])
    macro = feature_columns(["macro"])
    sector = feature_columns(["sector"])
    news = feature_columns(["news"])

    legacy_cols = base_pred_feats + feature_columns(["legacy"])
    tech_macro_cols = new_pred_feats + tech + macro + ["h"]
    sector_cols = new_pred_feats + tech + macro + sector + sector_pred_feats + ["h"]
    news_cols = new_pred_feats + tech + macro + news + ["h"]
    full_cols = new_pred_feats + tech + macro + sector + news + sector_pred_feats + ["h"]

    # Original ridge reproduction (lookahead) vs causal legacy ridge
    meta["ridge_legacy_lookahead"] = _lookahead_walk_forward_ridge(
        meta, legacy_cols, lam=args.lam_legacy, min_train=args.min_train)
    meta["ridge_legacy_causal"] = causal_walk_forward_ridge(
        meta, legacy_cols, lam=args.lam_legacy, min_train=args.min_train)
    meta["ridge_tech_macro"] = causal_walk_forward_ridge(
        meta, tech_macro_cols, lam=args.lam_full, min_train=args.min_train)
    meta["ridge_sector"] = causal_walk_forward_ridge(
        meta, sector_cols, lam=args.lam_full, min_train=args.min_train)
    meta["ridge_news"] = causal_walk_forward_ridge(
        meta, news_cols, lam=args.lam_full, min_train=args.min_train)
    meta["ridge_full"] = causal_walk_forward_ridge(
        meta, full_cols, lam=args.lam_full, min_train=args.min_train)

    # Residual stack: predict the error of the gated overlay (not the raw
    # return) using causal walk-forward ridge, then apply a damped adjustment.
    resid_tm_cols = tech + macro + sector_pred_feats + ["h"]
    resid_news_cols = tech + macro + news + sector_pred_feats + ["h"]
    meta["resid_tm"] = causal_walk_forward_ridge(
        meta, resid_tm_cols, lam=25.0, min_train=60, target_col="residual_gated")
    meta["resid_news"] = causal_walk_forward_ridge(
        meta, resid_news_cols, lam=25.0, min_train=60, target_col="residual_gated")

    # ------------------------------------------------------------------ variants
    records = []
    cover_base = []  # placeholder for band coverage check
    for _, row in meta.iterrows():
        fid = row["forecast_id"]
        h = int(row["h"])
        oc = float(row["origin_close"])
        mu = float(row["ret252"])
        actual = actual_mat.loc[fid].dropna().to_numpy(dtype=float)
        old = pred_old.loc[fid].dropna().to_numpy(dtype=float)
        new = pred_new.loc[fid].dropna().to_numpy(dtype=float)
        if len(new) != len(actual):
            continue
        neutral = abs(row["trend_dist"]) <= 0.02
        steps = np.arange(1, h + 1, dtype=float)

        variants: dict[str, np.ndarray] = {}
        variants["raw_baseline"] = old
        variants["flat_only"] = np.full(h, oc)
        variants["drift_only"] = drift_path(oc, mu, h)
        gated_old = old if neutral else blend_drift(old, oc, 0.1, mu)
        variants["gated_old_10_90"] = gated_old
        variants["raw_new"] = new
        for w in [0.1, 0.25, 0.5]:
            variants[f"gated_new_{w}"] = new if neutral else blend_drift(new, oc, w, mu)

        # Legacy ridge paths
        for name in ["ridge_legacy_lookahead", "ridge_legacy_causal"]:
            if np.isfinite(row[name]):
                delta = float(np.clip(float(row[name]) - float(row["r_pred_base"]), -0.15, 0.15))
                variants[name] = ramp_adjust(old, oc, delta)
        # Expanded ridge paths
        for name in ["ridge_tech_macro", "ridge_sector", "ridge_news", "ridge_full"]:
            if np.isfinite(row[name]):
                r_hat = float(np.clip(float(row[name]), -0.20, 0.20))
                variants[name + "_rampnew"] = ramp_adjust(
                    new, oc, r_hat - float(row["r_pred_new"]))
                variants[name + "_endpath"] = oc * np.exp(r_hat * steps / h)
        # Regime-gated hybrid: raw new in neutral, ridge end-path outside
        if np.isfinite(row["ridge_full"]):
            r_hat = float(row["ridge_full"])
            # cap extreme ridge predictions to a +/-20% horizon move
            r_hat = float(np.clip(r_hat, -0.20, 0.20))
            gate = new if neutral else oc * np.exp(r_hat * steps / h)
            variants["gated_neutral_ridge"] = gate
            # 50/50 blend of gated blend and ridge end path in log-return space
            r_gate = float(np.log((new[-1] if neutral else blend_drift(new, oc, 0.1, mu)[-1]) / oc))
            r_mix = 0.5 * r_gate + 0.5 * r_hat
            variants["hybrid_gated_ridge"] = ramp_adjust(
                new if neutral else blend_drift(new, oc, 0.1, mu), oc, r_mix - r_gate)
            # Same hybrid but anchored on the original (better) raw path
            r_gate_old = float(np.log(gated_old[-1] / oc))
            r_mix_old = 0.5 * r_gate_old + 0.5 * r_hat
            variants["hybrid_old_ridge"] = ramp_adjust(gated_old, oc, r_mix_old - r_gate_old)
        # Residual-stack variants on top of the original gated 10/90 overlay
        if np.isfinite(row["resid_tm"]):
            delta = float(np.clip(0.5 * float(row["resid_tm"]), -0.12, 0.12))
            variants["residual_tm_d0.5"] = ramp_adjust(gated_old, oc, delta)
        if np.isfinite(row["resid_news"]):
            delta = float(np.clip(1.0 * float(row["resid_news"]), -0.12, 0.12))
            variants["residual_news_d1.0"] = ramp_adjust(gated_old, oc, delta)

        if pred_t07 is not None and fid in pred_t07.index and h == 21:
            variants["raw_new_T07"] = pred_t07.loc[fid].dropna().to_numpy(dtype=float)

        for vname, p in variants.items():
            m = path_metrics(p, actual, oc, naive_mape=float(row["naive_mape"]))
            records.append({
                "variant": vname, "period": "dev" if row["dev"] else "eval",
                "horizon": h, "forecast_id": fid, "origin_date": row["origin_date"],
                "trend_regime": row["trend_regime"], "vol_regime": row["vol_regime"],
                **m,
            })

        if "p10" in bands_mat and fid in bands_mat["p10"].index:
            p10 = bands_mat["p10"].loc[fid].dropna().to_numpy()
            p90 = bands_mat["p90"].loc[fid].dropna().to_numpy()
            rec = {
                "forecast_id": fid, "period": "dev" if row["dev"] else "eval",
                "horizon": h, "range_cover": float(np.mean((actual >= p10) & (actual <= p90))),
                "end_cover": int(p10[-1] <= actual[-1] <= p90[-1]),
                "width_end_pct": float((p90[-1] - p10[-1]) / oc * 100.0),
            }
            # Empirically calibrated band from strictly realized prior residuals
            prior = meta[(meta["h"] == h) & (meta["end_date"] <= row["origin_date"])]
            prior = prior[prior["pred_end_new"].notna() & prior["actual_end"].notna()]
            if len(prior) >= 40:
                resid = np.log(prior["actual_end"] / prior["pred_end_new"])
                q10, q90 = np.quantile(resid, [0.10, 0.90])
                cal_lo = new * np.exp(q10 * steps / h)
                cal_hi = new * np.exp(q90 * steps / h)
                rec.update({
                    "cal_range_cover": float(np.mean((actual >= cal_lo) & (actual <= cal_hi))),
                    "cal_end_cover": int(cal_lo[-1] <= actual[-1] <= cal_hi[-1]),
                    "cal_width_end_pct": float((cal_hi[-1] - cal_lo[-1]) / oc * 100.0),
                })
            cover_base.append(rec)

    res = pd.DataFrame(records)
    res.to_csv(IMPROVED_DIR / "improved_forecasts.csv", index=False)
    summary = aggregate_metrics(res, ["variant", "horizon", "period"])
    summary.to_csv(IMPROVED_DIR / "improved_summary.csv", index=False)

    # Win vs baseline raw
    base_eval = res[(res.variant == "raw_baseline")][["forecast_id", "mape"]].rename(
        columns={"mape": "base_mape_row"})
    res2 = res.merge(base_eval, on="forecast_id", how="left")
    res2["win_vs_base"] = res2["mape"] < res2["base_mape_row"]
    wins = res2.groupby(["variant", "horizon", "period"], observed=True)["win_vs_base"].mean() * 100
    summary = summary.merge(wins.reset_index().rename(columns={"win_vs_base": "win_vs_base"}),
                            on=["variant", "horizon", "period"], how="left")
    summary.to_csv(IMPROVED_DIR / "improved_summary.csv", index=False)

    pd.set_option("display.width", 240)
    ev = summary[summary.period == "eval"].sort_values(["horizon", "median_mape"])
    print("\n=== Evaluation 2018-2026 ===")
    print(ev[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
              "hit_2", "beat_naive", "bias_end", "win_vs_base"]].round(2).to_string(index=False))
    dv = summary[summary.period == "dev"].sort_values(["horizon", "median_mape"])
    print("\n=== Development 2008-2017 ===")
    print(dv[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
              "hit_2", "beat_naive", "bias_end", "win_vs_base"]].round(2).to_string(index=False))

    # ------------------------------------------------------------------ band coverage
    if cover_base:
        band_df = pd.DataFrame(cover_base)
        agg = {
            "n": ("range_cover", "size"),
            "sample_path_cover": ("range_cover", "mean"),
            "sample_end_cover": ("end_cover", "mean"),
            "sample_width_end_pct": ("width_end_pct", "mean"),
        }
        if "cal_range_cover" in band_df.columns:
            agg.update({
                "cal_n": ("cal_range_cover", "count"),
                "cal_path_cover": ("cal_range_cover", "mean"),
                "cal_end_cover": ("cal_end_cover", "mean"),
                "cal_width_end_pct": ("cal_width_end_pct", "mean"),
            })
        band_summary = band_df.groupby(["period", "horizon"]).agg(**agg).reset_index()
        for c in ["sample_path_cover", "sample_end_cover", "cal_path_cover", "cal_end_cover"]:
            if c in band_summary.columns:
                band_summary[c] *= 100
        band_summary.to_csv(IMPROVED_DIR / "band_coverage.csv", index=False)
        print("\n=== Sample-path 10-90% band coverage (new median-forecast) ===")
        print(band_summary.round(2).to_string(index=False))

    # ------------------------------------------------------------------ sector forecast accuracy
    sector_rows = []
    for asset, short in [("banknifty", "bank"), ("niftyit", "it")]:
        try:
            tag, smeta = _discover_forecast_meta(asset, ["med3_T10", "med5_T10"])
            spath = _load_paths(asset, tag)
        except FileNotFoundError:
            continue
        smeta = smeta.copy()
        smeta["period"] = np.where(smeta["origin_date"] < DEV_END, "dev", "eval")
        smeta["origin_close"] = smeta["origin_close"].astype(float)
        smeta["pred_end"] = smeta["pred_end"].astype(float)
        smeta["actual_end"] = smeta["actual_end"].astype(float)
        smeta["end_err_pct"] = (smeta["pred_end"] / smeta["actual_end"] - 1.0) * 100.0
        smeta["end_dir_hit"] = (np.sign(smeta["pred_end"] - smeta["origin_close"]) ==
                                np.sign(smeta["actual_end"] - smeta["origin_close"])).astype(int)
        smeta["hit_2pct"] = (smeta["end_err_pct"].abs() <= 2.0).astype(int)
        smeta["asset"] = asset
        smeta["tag"] = tag
        # verify MAPE directly from paths
        spath = spath.copy()
        spath["abs_err_pct"] = np.abs(spath["pred"] / spath["actual"] - 1.0) * 100.0
        pm = spath.groupby("forecast_id")["abs_err_pct"].mean().rename("mape").reset_index()
        smeta = smeta.merge(pm, on="forecast_id", how="left")
        smeta.to_csv(IMPROVED_DIR / f"sector_forecasts_{short}.csv", index=False)
        for (period, horizon), g in smeta.groupby(["period", "horizon"]):
            sector_rows.append({
                "asset": asset, "period": period, "horizon": int(horizon), "n": len(g),
                "median_mape": g["mape"].median(), "mean_mape": g["mape"].mean(),
                "end_dir": g["end_dir_hit"].mean() * 100,
                "hit_2": g["hit_2pct"].mean() * 100,
                "bias_end": g["end_err_pct"].mean(),
            })
    if sector_rows:
        sector_summary = pd.DataFrame(sector_rows)
        sector_summary.to_csv(IMPROVED_DIR / "sector_forecast_summary.csv", index=False)
        print("\n=== Sector index forecasts ===")
        print(sector_summary.round(2).to_string(index=False))

    # ------------------------------------------------------------------ feature coefficients
    last = meta[meta.ridge_full.notna()]
    if len(last) > 30:
        coef_model = RidgeModel(lam=args.lam_full).fit(
            last, last["r_actual"].to_numpy(float), full_cols)
        coefs = coef_model.standardized_coefs().sort_values(key=np.abs, ascending=False)
        coefs.to_csv(IMPROVED_DIR / "ridge_full_coefficients.csv", header=["coef"])
        print("\n=== Full ridge standardized coefficients (in-sample) ===")
        print(coefs.round(4).to_string())

    # ------------------------------------------------------------------ chart
    plot_variants = ["raw_baseline", "raw_new", "gated_old_10_90", "gated_new_0.1",
                     "ridge_legacy_causal", "ridge_full_endpath", "ridge_news_endpath",
                     "ridge_tech_macro_endpath", "gated_neutral_ridge",
                     "hybrid_gated_ridge", "hybrid_old_ridge", "residual_tm_d0.5",
                     "residual_news_d1.0", "raw_new_T07", "drift_only"]
    plot_variants = [v for v in plot_variants if v in set(ev.variant)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, h in zip(axes, [21, 63]):
        sub = ev[(ev.horizon == h) & (ev.variant.isin(plot_variants))].sort_values(
            "median_mape", ascending=False)
        y = np.arange(len(sub))
        colors = ["#7f8c8d" if "raw_baseline" in v else "#1f77b4" if "news" in v or "full" in v
                  else "#2ca02c" if "sector" in v else "#c0392b" for v in sub.variant]
        ax.barh(y, sub.median_mape.to_numpy(), color=colors)
        for yi, m, d in zip(y, sub.median_mape.to_numpy(), sub.end_dir.to_numpy()):
            ax.text(m + 0.04, yi, f"{m:.2f}%  dir {d:.0f}%", va="center", fontsize=7.5)
        ax.set_yticks(y, sub.variant.to_numpy())
        ax.set_title(f"{h}-day horizon (eval 2018-2026)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Median path MAPE (%)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Improved Kronos variants on Nifty 50 - lower is better",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(IMPROVED_DIR / "improved_variants.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved results to {IMPROVED_DIR.resolve()}")


if __name__ == "__main__":
    main()
