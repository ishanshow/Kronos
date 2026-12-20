"""V2 live 1-month forecast: adaptive hedge + conditional bands + new data snapshot.

Run after `python nifty_v2_prepare.py` / nifty_v2_backtest.py caches exist:
    python nifty_v2_live_forecast.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nifty_improve import IMPROVED_DIR
from nifty_improve.data import load_nifty_daily
from nifty_improve.features import build_feature_frame, load_market_bundle
from nifty_improve.modeling import (
    ForecastConfig,
    KronosForecaster,
    blend_drift,
    blend_flat,
    drift_path,
)
from nifty_v2_backtest import build_v2_meta

OUT = IMPROVED_DIR / "v2" / "live"
OUT.mkdir(parents=True, exist_ok=True)


def conditional_quantiles(meta: pd.DataFrame, origin: pd.Timestamp, h: int,
                          vol21: float, trend_regime: str):
    """Scale the nearest cached horizon's residual quantiles to horizon h."""
    ref_h = h if (meta["h"] == h).any() else (21 if h <= 42 else 63)
    end = pd.to_datetime(meta["end_date"])
    prior = meta[(meta["h"] == ref_h) & (end <= origin) & meta["residual_gated"].notna()]
    resid = prior["residual_gated"].to_numpy(float)
    q10, q90 = np.quantile(resid, [0.10, 0.90])
    scale = np.sqrt(h / float(ref_h))
    sig = np.maximum(prior["vol21"].to_numpy(float) * np.sqrt(ref_h), 1e-5)
    zq10, zq90 = np.quantile(resid / sig, [0.10, 0.90])
    same = prior[prior["trend_regime"] == trend_regime]["residual_gated"].to_numpy(float)
    rq10, rq90 = np.quantile(same, [0.10, 0.90]) if len(same) >= 25 else (q10, q90)
    return {
        "global": (q10 * scale, q90 * scale),
        "vol": (zq10 * max(vol21, 1e-5) * np.sqrt(h),
                zq90 * max(vol21, 1e-5) * np.sqrt(h)),
        "regime": (rq10 * scale, rq90 * scale),
    }, len(prior)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument("--context", type=int, default=256)
    args = parser.parse_args()
    tag = args.tag or f"{args.horizon}d"

    nifty = load_nifty_daily(extended=True)
    last_date = nifty.index[-1]
    last_close = float(nifty["close"].iloc[-1])
    bundle = load_market_bundle(extended=True)
    features = build_feature_frame(bundle)
    last_feat = features.iloc[-1]

    meta, _, _ = build_v2_meta()
    meta["end_date"] = pd.to_datetime(meta["end_date"])
    h = args.horizon

    future_idx = pd.bdate_range(start=last_date, periods=h + 1)[1:]
    cfg = ForecastConfig(context=args.context, temperature=1.0, top_p=0.9,
                         sample_count=args.sample_count, sample_aggregate="mean", seed=42)
    forecaster = KronosForecaster(device=None)
    hist = nifty.iloc[-args.context:]
    raw_df = forecaster.predict_path(hist, future_idx, cfg)
    raw = raw_df["close"].to_numpy(float)
    sma200 = float(hist["close"].rolling(200).mean().iloc[-1])
    trend_dist = last_close / sma200 - 1.0
    neutral = abs(trend_dist) <= 0.02
    mu = float(np.log(hist["close"]).diff().tail(252).mean())
    drift = drift_path(last_close, mu, h)
    flat = blend_flat(raw, last_close, 0.0)
    gated = raw if neutral else blend_drift(raw, last_close, 0.1, mu)

    # Adaptive hedge weights from prior ended 1m forecasts (nearest horizon)
    names = ["raw", "gated", "drift", "flat"]
    ref_h = h if (meta["h"] == h).any() else 21
    prior = meta[(meta["h"] == ref_h) & (meta["end_date"] <= last_date)].sort_values("origin_date").tail(20)
    if len(prior) == 0:
        weights = {"raw": 1.0 if neutral else 0.1, "gated": 0.0, "drift": 0.0, "flat": 0.0}
        hedge = gated
    else:
        maes = np.array([prior[f"exp_mape_{k}"].mean() for k in names])
        w = (1.0 / (maes + 0.5)) ** 4.0
        w = w / w.sum()
        weights = {names[j]: float(w[j]) for j in range(len(names))}
        paths = {"raw": raw, "gated": gated, "drift": drift, "flat": flat}
        hedge = sum(weights[k] * paths[k] for k in names) if not neutral else raw

    # Conditional bands
    td = float(last_feat["trend_dist"])
    trend_regime = "neutral" if abs(td) <= 0.02 else ("bull" if td > 0 else "bear")
    qs, nprior = conditional_quantiles(meta, last_date, h, float(last_feat["vol21"]), trend_regime)
    steps = np.arange(1, h + 1, dtype=float) / h
    bands = {k: (hedge * np.exp(v[0] * steps), hedge * np.exp(v[1] * steps)) for k, v in qs.items()}
    # also regime band around raw/gated? chosen hedge band is primary

    out = pd.DataFrame({
        "date": future_idx,
        "nifty_v2_hedge": hedge,
        "nifty_raw": raw,
        "nifty_gated": gated,
        "nifty_drift": drift,
        "nifty_flat": flat,
        "band_global_p10": bands["global"][0], "band_global_p90": bands["global"][1],
        "band_vol_p10": bands["vol"][0], "band_vol_p90": bands["vol"][1],
        "band_regime_p10": bands["regime"][0], "band_regime_p90": bands["regime"][1],
    })
    out.to_csv(OUT / f"v2_forecast_{tag}.csv", index=False)

    # chart
    hist_tail = nifty.tail(120)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(hist_tail.index, hist_tail["close"], color="black", lw=1.5, label="Nifty 50 actual")
    ax.plot(future_idx, hedge, color="#1f77b4", lw=2.2, label="V2 adaptive hedge (recommended 1m)")
    ax.plot(future_idx, gated, color="#c0392b", lw=1.4, label="Original gated 10/90")
    ax.plot(future_idx, raw, color="#7f8c8d", lw=1.0, ls="--", label="Raw Kronos")
    ax.fill_between(future_idx, bands["regime"][0], bands["regime"][1], color="#1f77b4",
                    alpha=0.15, label="Regime conditional 10-90% band")
    ax.axvline(last_date, color="black", ls=":", lw=1)
    ax.set_title(f"V2 Nifty 50 {h}-day forecast — origin {last_date.date()} close {last_close:,.0f} "
                 f"({trend_regime})")
    ax.set_ylabel("Nifty 50")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"v2_forecast_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # markdown
    exp_ret = float(hedge[-1] / last_close - 1.0)
    lines = [
        f"# V2 live Nifty forecast ({h} trading days)",
        "",
        f"- Origin: **{last_date.date()}**, Nifty close **{last_close:,.2f}**",
        f"- Regime: **{trend_regime}** (trend_dist {trend_dist:+.2%}, trailing drift {mu*100:+.4f}%/day)",
        f"- **V2 adaptive hedge target: {hedge[-1]:,.0f} ({exp_ret:+.2%})**",
        f"- Original gated 10/90: {gated[-1]:,.0f} ({gated[-1]/last_close-1:+.2%})",
        f"- Raw Kronos: {raw[-1]:,.0f} ({raw[-1]/last_close-1:+.2%})",
        f"- Conditional 10-90% end band (regime): "
        f"**{bands['regime'][0][-1]:,.0f} - {bands['regime'][1][-1]:,.0f}** "
        f"(vol-scaled: {bands['vol'][0][-1]:,.0f} - {bands['vol'][1][-1]:,.0f}, "
        f"prior forecasts n={nprior})",
        f"- Hedge expert weights: " + ", ".join(f"{k}={v:.1%}" for k, v in weights.items()),
        "",
        "## New-data snapshot at origin",
        "",
        f"- Option PCR (near expiry): {last_feat.get('opt_pcr_oi_near', np.nan):.2f}; "
        f"ATM IV: {last_feat.get('opt_atm_iv', np.nan):.1%}; "
        f"IV skew: {last_feat.get('opt_iv_skew', np.nan):+.1%}; "
        f"IV term: {last_feat.get('opt_iv_term', np.nan):+.1%}",
        f"- Futures annualized basis: {last_feat.get('fut_basis_ann', np.nan):+.1%}; "
        f"Futures OI change: {last_feat.get('fut_oi_chg_pct', np.nan):+.1%}",
        f"- FII index futures net/long-short ratio: {last_feat.get('poi_fii_fut_net_ratio', np.nan):+.2f}; "
        f"FII option bullish ratio: {last_feat.get('poi_fii_opt_bullish_ratio', np.nan):+.2f}",
        f"- Breadth % above 50-DMA: {last_feat.get('breadth_pct_above_50dma', np.nan):.0%}; "
        f"% advancing: {last_feat.get('breadth_pct_adv', np.nan):.0%}; "
        f"FPI 21d flow z: {last_feat.get('flow_fpi_net_21d_z', np.nan):+.2f}",
        "",
    ]
    # milestone table for multi-week horizons (month-end points)
    if h > 21:
        df_out = out.set_index("date")
        month_ends = df_out.groupby(df_out.index.to_period("M")).tail(1)
        lines += ["", "## Month-end path", "",
                  "| Date | Hedge target | Regime band 10-90% | Vol-scaled band 10-90% |",
                  "|---|---:|---:|---:|"]
        for dt, r in month_ends.iterrows():
            lines.append(
                f"| {dt.date()} | {r['nifty_v2_hedge']:,.0f} "
                f"({r['nifty_v2_hedge']/last_close-1:+.2%}) | "
                f"{r['band_regime_p10']:,.0f} - {r['band_regime_p90']:,.0f} | "
                f"{r['band_vol_p10']:,.0f} - {r['band_vol_p90']:,.0f} |")
    (OUT / f"v2_forecast_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"V2 {h}d forecast: origin {last_date.date()} close {last_close:.1f}")
    print(f"  hedge end {hedge[-1]:.0f} ({exp_ret:+.2%}); gated {gated[-1]:.0f}; raw {raw[-1]:.0f}")
    print(f"  weights {weights}")
    print(f"  regime band {bands['regime'][0][-1]:.0f}-{bands['regime'][1][-1]:.0f}; "
          f"vol band {bands['vol'][0][-1]:.0f}-{bands['vol'][1][-1]:.0f}")
    print(f"Saved to {OUT.resolve()}")


if __name__ == "__main__":
    main()
