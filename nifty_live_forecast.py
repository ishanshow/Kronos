"""Live Nifty 50 forecast using the data-enriched Kronos ensemble.

Produces next-business-day 21-day (and optional 63-day) forecasts for Nifty 50,
Bank Nifty and Nifty IT with sampled confidence bands, incorporates the latest
news sentiment and sector/macro features, and writes a forecast CSV/chart and
a short markdown summary.

Run after the backtest caches exist:
    python nifty_live_forecast.py --horizon 21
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
from nifty_improve.features import (
    build_feature_frame,
    feature_columns,
    load_market_bundle,
)
from nifty_improve.modeling import (
    ForecastConfig,
    KronosForecaster,
    RidgeModel,
    blend_drift,
    ramp_adjust,
)
from nifty_improve.news import (
    HEADLINES_PATH,
    NEWS_DAILY_PATH,
    build_daily_news_features,
    fetch_live_news,
)

FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def next_business_days(last_date: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    return pd.bdate_range(start=last_date, periods=n + 1)[1:]


def gate_asset_path(sdf: pd.DataFrame, raw_path: np.ndarray) -> tuple[np.ndarray, str, float]:
    """Apply the same regime-gated 10/90 drift overlay to a sector index."""
    close = sdf["close"].dropna()
    last = float(close.iloc[-1])
    sma200 = close.rolling(200).mean().iloc[-1]
    trend_dist = last / float(sma200) - 1.0 if np.isfinite(sma200) else 0.0
    mu = float(np.log(close).diff().tail(252).mean())
    neutral = abs(trend_dist) <= 0.02
    if neutral:
        gated = raw_path
        regime = "neutral"
    else:
        gated = blend_drift(raw_path, last, 0.1, mu)
        regime = "bull" if trend_dist > 0 else "bear"
    return gated, regime, trend_dist


def build_full_ridge_training_meta():
    """Reuse the backtest metadata builder and fit the full feature model."""
    import nifty_improve_backtest as bt
    meta = bt.build_meta()
    meta = meta.dropna(subset=["r_pred_new"]).reset_index(drop=True)
    full_cols = (["r_pred_new"] + feature_columns(["tech"]) + feature_columns(["macro"])
                 + feature_columns(["sector"]) + feature_columns(["news"])
                 + ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel", "h"])
    return meta, full_cols


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument("--aggregate", default="mean", choices=["mean", "median"])
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--method", default="auto",
                        choices=["auto", "gated", "ridge", "residual_tm",
                                 "hybrid_gated_ridge", "gated_neutral_ridge"])
    parser.add_argument("--no-live-news", action="store_true")
    args = parser.parse_args()

    out_dir = IMPROVED_DIR / "live"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ data
    bundle = load_market_bundle(extended=True)
    nifty = bundle["nifty"]
    last_date = nifty.index[-1]
    print(f"Latest Nifty bar: {last_date.date()} close={nifty['close'].iloc[-1]:.2f}", flush=True)

    # ------------------------------------------------------------ news
    live_news = pd.DataFrame()
    if not args.no_live_news:
        try:
            live_news = fetch_live_news()
        except Exception as exc:  # pragma: no cover - network
            print(f"Live news fetch failed: {exc}")
    hist_daily = pd.DataFrame()
    if NEWS_DAILY_PATH.exists():
        hist_daily = pd.read_csv(NEWS_DAILY_PATH, index_col=0, parse_dates=True)

    news_for_features = hist_daily
    if len(live_news) and HEADLINES_PATH.exists():
        hist_items = pd.read_csv(HEADLINES_PATH, parse_dates=["date"])
        live_items = live_news.copy()
        live_items["date"] = pd.to_datetime(live_items["date"]).clip(upper=last_date)
        cols = ["date", "title", "source", "link", "published", "score",
                "sent_norm", "pos_hits", "neg_hits", "events"]
        for c in cols:
            if c not in live_items.columns:
                live_items[c] = ""
        for c in cols:
            if c not in hist_items.columns:
                hist_items[c] = ""
        combined = pd.concat([hist_items[cols], live_items[cols]], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "title"], keep="last")
        news_for_features = build_daily_news_features(combined, save=False)
        print(f"Combined live+historical headlines: {len(combined)}; "
              f"latest-day live sentiment: "
              f"{live_items['sent_norm'].mean():+.3f}", flush=True)

    features = build_feature_frame(bundle, news_daily=news_for_features, news_lag=0)
    last_feat = features.iloc[-1]

    # ------------------------------------------------------------ forecasts
    future_idx = next_business_days(last_date, args.horizon)
    cfg = ForecastConfig(context=args.context, sample_count=args.sample_count,
                         sample_aggregate=args.aggregate, temperature=1.0)
    forecaster = KronosForecaster(device=None)
    print(f"Forecasting with Kronos on {forecaster.device}...", flush=True)

    nifty_path, bands = forecaster.predict_path(
        nifty.iloc[-args.context:], future_idx, cfg, return_bands=True)
    sector_paths = {}
    for asset in ["banknifty", "niftyit"]:
        sdf = bundle["sectors"][asset]
        sdf = sdf.dropna(subset=["close"])
        # ensure future timestamps follow the sector's own calendar boundary
        p = forecaster.predict_path(sdf.iloc[-args.context:], future_idx, cfg)
        sector_paths[asset] = p
        print(f"  {asset}: {sdf['close'].iloc[-1]:.2f} -> {p['close'].iloc[-1]:.2f}", flush=True)

    last_close = float(nifty["close"].iloc[-1])
    r_pred_new = float(np.log(nifty_path["close"].iloc[-1] / last_close))
    r_pred_bank = float(np.log(sector_paths["banknifty"]["close"].iloc[-1] /
                               bundle["sectors"]["banknifty"]["close"].iloc[-1]))
    r_pred_it = float(np.log(sector_paths["niftyit"]["close"].iloc[-1] /
                             bundle["sectors"]["niftyit"]["close"].iloc[-1]))
    print(f"Predicted {args.horizon}d log returns: Nifty {r_pred_new:+.2%}, "
          f"Bank {r_pred_bank:+.2%}, IT {r_pred_it:+.2%}")

    # ------------------------------------------------------------ ridge
    meta, full_cols = build_full_ridge_training_meta()
    meta = meta[pd.to_datetime(meta["end_date"]) <= last_date].reset_index(drop=True)
    ridge = RidgeModel(lam=10.0).fit(meta, meta["r_actual"].to_numpy(float), full_cols)
    base_row = {
        **{c: last_feat.get(c, 0.0) for c in set(full_cols + feature_columns(["tech"]) + feature_columns(["macro"]))},
        "r_pred_new": r_pred_new,
        "r_pred_bank": r_pred_bank,
        "r_pred_it": r_pred_it,
        "r_pred_bank_rel": r_pred_bank - r_pred_new,
        "r_pred_it_rel": r_pred_it - r_pred_new,
        "h": args.horizon,
    }
    live_row = pd.DataFrame([{c: base_row.get(c, 0.0) for c in full_cols}])
    r_hat = float(np.clip(ridge.predict(live_row)[0], -0.20, 0.20))
    print(f"Ridge full predicted {args.horizon}d log return: {r_hat:+.2%}")

    # Residual-stack model on top of the gated overlay (3-month refinement)
    resid_cols = (feature_columns(["tech"]) + feature_columns(["macro"])
                  + ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel", "h"])
    resid_model = RidgeModel(lam=25.0).fit(meta, meta["residual_gated"].to_numpy(float), resid_cols)
    resid_live_row = pd.DataFrame([{c: base_row.get(c, 0.0) for c in resid_cols}])
    r_resid = float(resid_model.predict(resid_live_row)[0])
    print(f"Residual-stack predicted gated-overlay correction: {r_resid:+.2%}")

    # ------------------------------------------------------------ overlays
    mu = float(last_feat["ret252"])
    neutral = abs(float(last_feat["trend_dist"])) <= 0.02
    raw = nifty_path["close"].to_numpy(dtype=float)
    steps = np.arange(1, args.horizon + 1, dtype=float)
    gated = raw if neutral else blend_drift(raw, last_close, 0.1, mu)
    ridge_path = last_close * np.exp(r_hat * steps / args.horizon)
    r_gate = float(np.log(gated[-1] / last_close))

    method = args.method
    if method == "auto":
        method = "residual_tm" if args.horizon >= 63 else "gated"
    if method == "gated":
        final_path = gated
    elif method == "ridge":
        final_path = ridge_path
    elif method == "residual_tm":
        delta = float(np.clip(0.5 * r_resid, -0.12, 0.12))
        final_path = ramp_adjust(gated, last_close, delta)
    elif method == "gated_neutral_ridge":
        final_path = raw if neutral else ridge_path
    else:  # hybrid_gated_ridge
        r_mix = 0.5 * r_gate + 0.5 * r_hat
        final_path = ramp_adjust(gated, last_close, r_mix - r_gate)

    exp_ret = float(final_path[-1] / last_close - 1.0)
    regime = "neutral" if neutral else ("bull" if last_feat["trend_dist"] > 0 else "bear")
    print(f"Regime={regime} trend_dist={last_feat['trend_dist']:+.2%} "
          f"method={method} expected={exp_ret:+.2%} "
          f"target={final_path[-1]:.1f}")

    # Sector overlays (apply the same drift/gating discipline as Nifty)
    sector_final = {}
    sector_regime = {}
    for asset in ["banknifty", "niftyit"]:
        sdf = bundle["sectors"][asset].dropna(subset=["close"])
        s_raw = sector_paths[asset]["close"].to_numpy(dtype=float)
        s_gated, s_reg, s_td = gate_asset_path(sdf, s_raw)
        sector_final[asset] = s_gated
        sector_regime[asset] = (s_reg, s_td)

    # Empirically calibrated 10-90% band from realized gated-overlay residuals
    cal_p10 = cal_p90 = None
    hm = meta[meta["h"] == args.horizon].copy()
    hm_eval = hm[hm["origin_date"] >= pd.Timestamp("2018-01-01")]
    if len(hm_eval) < 30:
        hm_eval = hm
    if len(hm_eval) >= 20 and "residual_gated" in hm_eval.columns:
        resid = hm_eval["residual_gated"].dropna()
        q10, q90 = np.quantile(resid, [0.10, 0.90])
        cal_p10 = final_path * np.exp(q10 * steps / args.horizon)
        cal_p90 = final_path * np.exp(q90 * steps / args.horizon)
        print(f"Empirical gated-overlay error quantiles ({len(resid)} forecasts): "
              f"q10={q10:+.2%}, q90={q90:+.2%}", flush=True)

    # ------------------------------------------------------------ save outputs
    out = pd.DataFrame({
        "date": future_idx,
        "nifty_final": final_path,
        "nifty_raw": raw,
        "nifty_gated": gated,
        "nifty_ridge": ridge_path,
        "nifty_p10": bands["p10"].to_numpy(),
        "nifty_p90": bands["p90"].to_numpy(),
        "nifty_cal_p10": cal_p10 if cal_p10 is not None else np.nan,
        "nifty_cal_p90": cal_p90 if cal_p90 is not None else np.nan,
        "banknifty_raw": sector_paths["banknifty"]["close"].to_numpy(),
        "banknifty_final": sector_final["banknifty"],
        "niftyit_raw": sector_paths["niftyit"]["close"].to_numpy(),
        "niftyit_final": sector_final["niftyit"],
    })
    out_path = out_dir / f"forecast_{args.horizon}d.csv"
    out.to_csv(out_path, index=False)

    # chart
    hist_tail = nifty.tail(120)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(hist_tail.index, hist_tail["close"], color="black", label="Nifty 50 actual")
    ax.plot(future_idx, final_path, color="#c0392b", linewidth=2, label=f"Final ({method})")
    ax.plot(future_idx, raw, color="#7f8c8d", linewidth=1.2, label="Kronos raw path")
    ax.fill_between(future_idx, bands["p10"], bands["p90"], color="#7f8c8d", alpha=0.18,
                    label="Kronos 10-90% sample band")
    if cal_p10 is not None:
        ax.fill_between(future_idx, cal_p10, cal_p90, color="#e67e22", alpha=0.14,
                        label="Empirically calibrated 10-90% band")
    ax.axvline(last_date, color="black", linestyle=":", linewidth=1)
    ax.set_title(f"Nifty 50 {args.horizon}-day forecast from {last_date.date()} "
                 f"({regime} regime)")
    ax.set_ylabel("Index level")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    chart_path = out_dir / f"forecast_{args.horizon}d.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # markdown summary
    lines = [
        f"# Live Nifty forecast ({args.horizon} trading days)",
        "",
        f"- Origin: **{last_date.date()}**, Nifty close **{last_close:,.2f}**",
        f"- Regime: **{regime}** (trend_dist {last_feat['trend_dist']:+.2%}, "
        f"trailing drift {mu:+.4%}/day)",
        f"- Method: `{method}`",
        f"- Expected return: **{exp_ret:+.2%}** -> target **{final_path[-1]:,.0f}**",
        f"- Raw Kronos path end: **{raw[-1]:,.0f}** "
        f"({r_pred_new:+.2%}); sample 10-90% band at end: "
        f"**{bands['p10'].iloc[-1]:,.0f} - {bands['p90'].iloc[-1]:,.0f}**",
        (f"- Empirically calibrated 10-90% band at end: "
         f"**{cal_p10[-1]:,.0f} - {cal_p90[-1]:,.0f}**" if cal_p10 is not None else
         "- Empirical band unavailable (no cached historical residuals)"),
        f"- Ridge full model predicted return: **{r_hat:+.2%}**",
        f"- Bank Nifty raw Kronos: **{sector_paths['banknifty']['close'].iloc[-1]:,.0f}** "
        f"({r_pred_bank:+.2%}); gated 10/90: **{sector_final['banknifty'][-1]:,.0f}** "
        f"({sector_regime['banknifty'][0]}, trend {sector_regime['banknifty'][1]:+.1%})",
        f"- Nifty IT raw Kronos: **{sector_paths['niftyit']['close'].iloc[-1]:,.0f}** "
        f"({r_pred_it:+.2%}); gated 10/90: **{sector_final['niftyit'][-1]:,.0f}** "
        f"({sector_regime['niftyit'][0]}, trend {sector_regime['niftyit'][1]:+.1%})",
        "",
    ]
    if len(live_news):
        day = live_news["date"].max()
        recent = live_news[live_news["date"] >= pd.Timestamp(day) - pd.offsets.Day(3)]
        sent = recent["sent_norm"].mean()
        lines += [
            "## Latest news sentiment",
            "",
            f"- Headlines analysed (last 3 days): **{len(recent)}**, "
            f"mean sentiment **{sent:+.2f}**",
            "",
            "**Most positive headlines**",
            "",
        ]
        for _, r in recent.sort_values("sent_norm", ascending=False).head(3).iterrows():
            lines.append(f"- {r['sent_norm']:+.2f} | {r['title'][:140]} ({r['source']})")
        lines += ["", "**Most negative headlines**", ""]
        for _, r in recent.sort_values("sent_norm").head(3).iterrows():
            lines.append(f"- {r['sent_norm']:+.2f} | {r['title'][:140]} ({r['source']})")
        lines.append("")
    md_path = out_dir / f"forecast_{args.horizon}d.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out_path.resolve()} and {md_path.resolve()}")


if __name__ == "__main__":
    main()
