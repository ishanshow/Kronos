"""Re-test November and December 2026 cases with V2 adaptive hedge model.

Uses the same expert paths saved by nifty_case_validation.py, causal hedge
weights from prior ended 1m forecasts, and the V2 conditional bands.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nifty_improve import IMPROVED_DIR
from nifty_improve.features import build_feature_frame, feature_columns, load_market_bundle
from nifty_improve.modeling import RidgeModel, path_metrics, ramp_adjust
from nifty_v2_backtest import build_v2_meta

CASES = IMPROVED_DIR / "cases"
V2 = IMPROVED_DIR / "v2"
OUT = V2 / "cases"
OUT.mkdir(parents=True, exist_ok=True)


def band_from_prior(meta: pd.DataFrame, origin: pd.Timestamp, h: int, vol21: float,
                    trend_regime: str):
    end = pd.to_datetime(meta["end_date"])
    prior = meta[(meta["h"] == h) & (end <= origin) & meta["residual_gated"].notna()]
    resid = prior["residual_gated"].to_numpy(float)
    q10, q90 = np.quantile(resid, [0.10, 0.90])
    sig = np.maximum(prior["vol21"].to_numpy(float) * np.sqrt(h), 1e-5)
    zq10, zq90 = np.quantile(resid / sig, [0.10, 0.90])
    same = prior[prior["trend_regime"] == trend_regime]["residual_gated"].to_numpy(float)
    rq10, rq90 = (np.quantile(same, [0.10, 0.90]) if len(same) >= 25 else (q10, q90))
    return {
        "global": (q10, q90),
        "vol": (zq10 * max(vol21, 1e-5) * np.sqrt(h),
                zq90 * max(vol21, 1e-5) * np.sqrt(h)),
        "regime": (rq10, rq90),
    }


def main():
    meta, meta_paths, _ = build_v2_meta()
    meta["end_date"] = pd.to_datetime(meta["end_date"])
    bundle = load_market_bundle(extended=True)
    features = build_feature_frame(bundle)
    tech = feature_columns(["tech"])
    macro = feature_columns(["macro"])
    options = feature_columns(["options"])
    breadth = feature_columns(["breadth"])
    part = feature_columns(["participant"])
    flow = feature_columns(["flow"])
    spred = ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel"]
    resid_all_cols = tech + macro + options + breadth + part + flow + spred + ["h"]
    names = ["raw", "gated", "drift", "flat"]

    all_rows = []
    for label in ["nov_2026", "dec_2026"]:
        df = pd.read_csv(CASES / f"{label}_forecast_vs_actual.csv", parse_dates=["date"])
        mrow = pd.read_csv(CASES / f"{label}_metrics.csv").iloc[0]
        origin = pd.Timestamp(mrow["origin_date"])
        h = len(df)
        experts = {
            "raw": df["nifty_raw"].to_numpy(float),
            "gated": df["nifty_gated"].to_numpy(float),
            "drift": df["nifty_drift_only"].to_numpy(float),
            "flat": df["nifty_flat"].to_numpy(float),
        }
        actual = df["nifty_actual"].to_numpy(float)
        realized = np.isfinite(actual)
        c = float(mrow["origin_close"])

        # causal hedge weights (last 20 ended 1m forecasts)
        prior = meta[(meta["h"] == 21) & (meta["end_date"] <= origin)]
        prior = prior.sort_values("origin_date").tail(20)
        maes = np.array([prior[f"exp_mape_{k}"].mean() for k in names])
        w = (1.0 / (maes + 0.5)) ** 4.0
        w = w / w.sum()
        hedge = sum(w[j] * experts[names[j]] for j in range(len(names)))
        weights = {names[j]: float(w[j]) for j in range(len(names))}

        # causal residual-all-new model
        tr = meta[meta["end_date"] <= origin]
        resid_model = RidgeModel(lam=100.0).fit(tr, tr["residual_gated"].to_numpy(float), resid_all_cols)
        live_row = pd.DataFrame([{c_: features.loc[origin, c_] if c_ in features.columns else 0.0
                                  for c_ in resid_all_cols}])
        live_row["h"] = 21
        r_resid = float(resid_model.predict(live_row)[0])
        resid_path = ramp_adjust(experts["gated"], c, float(np.clip(0.25 * r_resid, -0.12, 0.12)))

        # conditional bands around hedge path
        lastfeat = features.loc[origin]
        td = float(lastfeat["trend_dist"])
        trend_regime = "neutral" if abs(td) <= 0.02 else ("bull" if td > 0 else "bear")
        bands = band_from_prior(meta, origin, 21, float(lastfeat["vol21"]), trend_regime)
        steps = np.arange(1, h + 1, dtype=float) / h
        band_paths = {}
        for bname, (qlo, qhi) in bands.items():
            band_paths[bname] = (hedge * np.exp(qlo * steps), hedge * np.exp(qhi * steps))

        variants = {
            "raw": experts["raw"], "gated": experts["gated"], "drift": experts["drift"],
            "flat": experts["flat"], "hedge_1m": hedge, "resid_all_new_d0.25": resid_path,
        }
        for vname, p in variants.items():
            m = path_metrics(p[realized], actual[realized], c)
            rec = {"case": label, "origin_date": str(origin.date()), "horizon": h,
                   "variant": vname, "n_realized": int(realized.sum()),
                   "regime": trend_regime, "weights": str(weights),
                   **m}
            for bname, (lo, hi) in band_paths.items():
                rec[f"band_{bname}_cover"] = float(np.mean(
                    (actual[realized] >= lo[realized]) & (actual[realized] <= hi[realized])) * 100)
            all_rows.append(rec)
        out_df = df.copy()
        out_df["nifty_hedge_1m"] = hedge
        out_df["nifty_resid_all_new"] = resid_path
        for bname, (lo, hi) in band_paths.items():
            out_df[f"hedge_cal_p10_{bname}"] = lo
            out_df[f"hedge_cal_p90_{bname}"] = hi
        out_df.to_csv(OUT / f"{label}_v2_forecast.csv", index=False)

        # chart
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.plot(df["date"], experts["raw"], color="#7f8c8d", ls="--", lw=1.2, label="Raw Kronos")
        ax.plot(df["date"], experts["gated"], color="#c0392b", lw=1.6, label="Gated 10/90 (old)")
        ax.plot(df["date"], hedge, color="#1f77b4", lw=2.1, label="V2 adaptive hedge")
        ax.plot(df["date"], resid_path, color="#2ca02c", lw=1.5, ls="-.", label="V2 resid-all-new")
        lo, hi = band_paths["regime"]
        ax.fill_between(df["date"], lo, hi, color="#1f77b4", alpha=0.12, label="Regime conditional band")
        ax.plot(df["date"][realized], actual[realized], color="black", lw=2.2, marker="o", ms=3,
                label="Actual")
        ax.set_title(f"{label.upper()} V2 — origin {origin.date()} close {c:,.0f}")
        ax.set_ylabel("Nifty 50")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"{label}_v2_forecast.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n{label}: origin {origin.date()} weights={weights}")
        print(pd.DataFrame([r for r in all_rows if r['case'] == label])[
            ["variant", "n_realized", "mape", "end_err_pct", "end_dir_hit", "hit_2pct",
             "beat_naive", "band_global_cover", "band_vol_cover", "band_regime_cover"]].round(2).to_string(index=False))

    pd.DataFrame(all_rows).to_csv(OUT / "v2_case_summary.csv", index=False)
    print(f"\nSaved V2 cases to {OUT.resolve()}")


if __name__ == "__main__":
    main()
