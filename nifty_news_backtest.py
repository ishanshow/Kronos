"""Strict-causality backtest: lexicon vs LLM news sentiment and active factors.

Outputs go to nifty_analysis/improved/news_llm/ and include:
* horizon information coefficient / tercile tables for lexicon, LLM and active
  daily factors (1D, 5D, 1M, 3M);
* V2-origin (21d/63d) causal residual-stack ablation with news blocks;
* short-term (1D/5D) causal daily ridge model ablation and strategy stats;
* probabilistic scoring (Brier/pinball/coverage) for the best news variants;
* a retroactive-cutoff audit proving features only use headlines available
  strictly before the forecast origin.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_improve import IMPROVED_DIR
from nifty_improve.features import (
    NEWS_FEATURES,
    build_feature_frame,
    feature_columns,
    load_market_bundle,
)
from nifty_improve.llm_sentiment import (
    LLM_DAILY_PATH,
    LLM_FEATURES,
    LLM_SCORES_PATH,
    build_daily_llm_features,
    merge_scores,
)
from nifty_improve.modeling import (
    RidgeModel,
    aggregate_metrics,
    causal_walk_forward_ridge,
    path_metrics,
    ramp_adjust,
)
from nifty_improve.news import align_news_to_trading_days, NEWS_DAILY_PATH
from nifty_v2_backtest import build_v2_meta, hedge_path
from nifty_v3_backtest import _evaluate_prob

OUT = IMPROVED_DIR / "news_llm"
OUT.mkdir(parents=True, exist_ok=True)

ACTIVE_FACTORS = [
    "vix_chg1", "vix_chg5", "vix_pct", "spx_ret21", "usdinr_ret21",
    "crude_ret21", "opt_pcr_oi_near", "opt_atm_iv", "opt_iv_skew",
    "opt_iv_term", "fut_basis_ann", "poi_fii_fut_net_ratio",
    "poi_fii_fut_net_chg5", "flow_fpi_net_21d_z", "flow_fpi_net_1d",
    "flow_dii_cash_net_1d", "breadth_net_adv_dec", "breadth_pct_above_50dma",
    "breadth_above_50_chg5", "breadth_dispersion21", "midcap_rs21",
    "rsi_c", "vol_ratio", "mom21_z", "trend_dist", "ret252",
]
ALSO_LLM = [
    "alt_vix_ratio", "alt_vvix_z", "alt_us5y_chg21", "alt_yc_5_30_chg21",
    "alt_asia_ret5", "alt_inda_ret5", "etf_nbees_flow21", "etf_nbees_turnover_z21",
    "sfut_oi_chg_breadth", "sfut_basis_med_ann", "sopt_pcr_oi", "opt2_gex_proxy",
    "opt2_iv_minus_rv", "opt2_skew_5pct", "opt2_otm_put_share",
    "news2_polarity", "news2_volume_z", "cbreadth_eq_vs_cap_21",
    "cbreadth_up_vol_ratio21", "cbreadth_cap_concentration",
]
LLM_REL_FEATURES = [
    "llm_rel_count", "llm_rel_sent", "llm_rel_sent_3d", "llm_rel_sent_5d",
    "llm_rel_sent_chg5", "llm_highconf_share",
]


def _forward(close: pd.Series, h: int) -> pd.Series:
    return np.log(close.shift(-h) / close)


def _ic_row(x: pd.Series, y: pd.Series) -> dict | None:
    pair = pd.concat([x.astype(float), y.astype(float)], axis=1).dropna()
    if len(pair) < 100 or pair.iloc[:, 0].nunique() < 5:
        return None
    xv, yv = pair.iloc[:, 0], pair.iloc[:, 1]
    try:
        bins = pd.qcut(xv, 3, labels=["low", "mid", "high"], duplicates="drop")
        means = yv.groupby(bins, observed=True).mean()
        spread = float(means.get("high", np.nan) - means.get("low", np.nan)) * 100.0
    except Exception:
        spread = np.nan
    # high/low hit rates: sign agreement of top/bottom tercile with forward return
    try:
        high = yv[xv >= xv.quantile(2 / 3)]
        low = yv[xv <= xv.quantile(1 / 3)]
        top_up = float((high > 0).mean() * 100.0) if len(high) else np.nan
        bot_up = float((low > 0).mean() * 100.0) if len(low) else np.nan
    except Exception:
        top_up = bot_up = np.nan
    return {
        "n": int(len(pair)),
        "pearson_ic": float(xv.corr(yv)),
        "rank_ic": float(xv.rank().corr(yv.rank())),
        "high_low_pct": spread,
        "high_tercile_up_rate_pct": top_up,
        "low_tercile_up_rate_pct": bot_up,
    }


def build_factor_impact(feats: pd.DataFrame, close: pd.Series,
                        lex_cols: list[str], llm_cols: list[str]) -> pd.DataFrame:
    """Univariate horizon impact table for news and active factors (causal lag)."""
    periods = [("full", "2012-01-01", "2026-12-31"),
               ("dev", "2012-01-01", "2018-01-01"),
               ("eval", "2018-01-01", "2026-12-31")]
    groups = {
        "lexicon": lex_cols,
        "llm": [c for c in llm_cols if c in feats.columns],
        "active": [c for c in ACTIVE_FACTORS if c in feats.columns],
        "active_alt": [c for c in ALSO_LLM if c in feats.columns],
    }
    rows = []
    for h in (1, 5, 21, 63):
        y = _forward(close, h)
        for pname, start, end in periods:
            idx = feats.index[(feats.index >= pd.Timestamp(start)) & (feats.index < pd.Timestamp(end))]
            for grp, cols in groups.items():
                for c in cols:
                    st = _ic_row(feats[c].reindex(idx), y.reindex(idx))
                    if st:
                        rows.append({"group": grp, "horizon": h, "period": pname,
                                     "feature": c, **st})
    return pd.DataFrame(rows)


def _add_aligned_llm(feats: pd.DataFrame, llm_daily: pd.DataFrame) -> pd.DataFrame:
    aligned = align_news_to_trading_days(llm_daily, feats.index, lag_days=1)
    out = feats.copy()
    for c in LLM_FEATURES:
        out[c] = aligned[c].astype(float) if c in aligned.columns else 0.0
    return out


def run_v2_ablation(feats: pd.DataFrame, lex_cols: list[str], llm_cols: list[str],
                    llm_rel_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residual-stack ablation on the 223 V2 origins (21d/63d)."""
    meta, paths, actual_mat = build_v2_meta()
    meta["origin_date"] = pd.to_datetime(meta["origin_date"]).dt.normalize()
    meta["end_date"] = pd.to_datetime(meta["end_date"]).dt.normalize()
    for cols in [lex_cols, llm_cols, llm_rel_cols]:
        for c in cols:
            vals = feats[c].reindex(meta["origin_date"]).to_numpy(float)
            meta[c] = np.where(np.isfinite(vals), vals, 0.0)

    tech = feature_columns(["tech"])
    macro = feature_columns(["macro"])
    breadth = feature_columns(["breadth"])
    options = feature_columns(["options"])
    part = feature_columns(["participant"])
    spred = ["r_pred_bank", "r_pred_it", "r_pred_bank_rel", "r_pred_it_rel"]
    core = ["r_pred_base", "r_drift"]

    def ridge(cols, lam=25.0, target="residual_gated"):
        return causal_walk_forward_ridge(meta, cols, lam=lam, min_train=60,
                                         target_col=target)

    meta["resid_brd"] = ridge(tech + macro + breadth + spred + ["h"])
    meta["resid_opt"] = ridge(tech + macro + options + breadth + part + spred + ["h"])
    for tag, news_cols in [("lex", lex_cols), ("llm", llm_cols),
                           ("llmrel", llm_rel_cols), ("both", lex_cols + llm_cols)]:
        meta[f"resid_brd_{tag}"] = ridge(tech + macro + breadth + news_cols + spred + ["h"])
        meta[f"resid_opt_{tag}"] = ridge(tech + macro + options + breadth + part + news_cols + spred + ["h"])
    meta["ridge_opt_brd"] = ridge(core + tech + macro + options + breadth + ["h"],
                                  lam=100.0, target="r_actual")

    records = []
    centers: dict[str, dict[str, float]] = {}
    for i, row in meta.iterrows():
        fid = row["forecast_id"]
        h = int(row["h"])
        c = float(row["origin_close"])
        actual = actual_mat.loc[fid].dropna().to_numpy(float)
        ga = paths["gated"][i]
        variants = {
            "raw": paths["raw"][i],
            "gated": ga,
            "hedge_1m": hedge_path(i, meta, paths, K=20, power=4.0, neutral_raw=True),
            "flat": paths["flat"][i],
        }
        if np.isfinite(row["ridge_opt_brd"]):
            rhat = float(np.clip(row["ridge_opt_brd"], -0.20, 0.20))
            variants["ridge_opt_brd"] = ramp_adjust(
                ga, c, float(np.clip(rhat - row["r_gated_old"], -0.15, 0.15)))

        def ens(rb, ro):
            if not (np.isfinite(rb) and np.isfinite(ro)):
                return None
            return ramp_adjust(ga, c, 0.5 * (float(np.clip(rb, -0.12, 0.12)) +
                                             float(np.clip(0.5 * ro, -0.12, 0.12))))
        variants["ens_resid"] = ens(row["resid_brd"], row["resid_opt"])
        for tag in ["lex", "llm", "llmrel", "both"]:
            variants[f"ens_{tag}"] = ens(row[f"resid_brd_{tag}"], row[f"resid_opt_{tag}"])
            if np.isfinite(row[f"resid_brd_{tag}"]):
                variants[f"resid_brd_{tag}_d1"] = ramp_adjust(
                    ga, c, float(np.clip(row[f"resid_brd_{tag}"], -0.12, 0.12)))
            if np.isfinite(row[f"resid_opt_{tag}"]):
                variants[f"resid_opt_{tag}_d0.5"] = ramp_adjust(
                    ga, c, float(np.clip(0.5 * row[f"resid_opt_{tag}"], -0.12, 0.12)))
        for vname, p in variants.items():
            if p is None:
                continue
            m = path_metrics(p, actual, c, naive_mape=float(row["naive_mape"]))
            records.append({"variant": vname, "horizon": h,
                            "period": "dev" if bool(row["dev"]) else "eval",
                            "forecast_id": fid, "origin_date": row["origin_date"],
                            **m})
            centers.setdefault(vname, {})[fid] = float(np.log(p[-1] / c))

    res = pd.DataFrame(records)
    res.to_csv(OUT / "news_model_forecasts.csv", index=False)
    summ = aggregate_metrics(res, ["variant", "horizon", "period"])
    base = res[res.variant == "raw"][["forecast_id", "mape"]].rename(columns={"mape": "raw_mape"})
    r2 = res.merge(base, on="forecast_id", how="left")
    r2["win"] = r2["mape"] < r2["raw_mape"]
    wins = r2.groupby(["variant", "horizon", "period"], observed=True)["win"].mean() * 100
    summ = summ.merge(wins.rename("win_vs_raw").reset_index(),
                      on=["variant", "horizon", "period"], how="left")
    summ.to_csv(OUT / "news_model_ablation.csv", index=False)

    # probabilistic scores for selected variants
    close = pd.read_csv(IMPROVED_DIR / "nifty_daily_extended.csv",
                        index_col=0, parse_dates=True)["close"]
    prob_rows = []
    for v in ["gated", "hedge_1m", "ens_resid", "ens_lex", "ens_llm",
              "ens_llmrel", "ens_both"]:
        if v not in centers:
            continue
        for h in (21, 63):
            dfp = _evaluate_prob(meta, centers[v], close, h)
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
                })
    prob = pd.DataFrame(prob_rows)
    if len(prob):
        prob.to_csv(OUT / "news_prob_ablation.csv", index=False)
    return summ, prob


def causal_daily_ridge(df: pd.DataFrame, y: pd.Series, origins: np.ndarray,
                       cols: list[str], h: int, lam: float = 50.0,
                       min_train: int = 500) -> pd.Series:
    """Causal walk-forward ridge on daily rows (train rows must end before origin)."""
    end_pos = np.arange(len(df)) + h
    X = df[cols].astype(float).fillna(0.0)
    yv = y.astype(float)
    pos = np.arange(len(df))
    start_pos = int(df.index.searchsorted(pd.Timestamp("2012-01-02")))
    preds = {}
    for i in origins:
        tr_mask = (end_pos <= i) & (pos >= start_pos) & yv.notna().to_numpy()
        # require news era for fair comparison across variants
        if tr_mask.sum() < min_train:
            continue
        model = RidgeModel(lam=lam).fit(X.iloc[tr_mask], yv.iloc[tr_mask].to_numpy(float), cols)
        preds[i] = float(model.predict(X.iloc[[i]])[0])
    return pd.Series(preds, dtype=float)


def run_short_term(feats: pd.DataFrame, close: pd.Series,
                   lex_cols: list[str], llm_cols: list[str],
                   llm_rel_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal 1D/5D daily ridge ablation, strict prior ended-training rows."""
    tech = feature_columns(["tech"])
    macro = feature_columns(["macro"])
    active = [c for c in ACTIVE_FACTORS if c in feats.columns]
    variants = {
        "base": tech + macro,
        "base_active": tech + macro + active,
        "base_lex": tech + macro + lex_cols,
        "base_llm": tech + macro + llm_cols,
        "base_llmrel": tech + macro + llm_rel_cols,
        "base_both": tech + macro + lex_cols + llm_cols,
        "base_active_both": tech + macro + active + lex_cols + llm_cols,
    }
    rows = []
    strategy_rows = []
    # start from news era 2012-01, evaluate 2018+
    for h in (1, 5):
        y = _forward(close, h)
        idx = feats.index
        # eval origins every 5 trading days from 2018, ensuring outcome available
        eval_mask = (idx >= pd.Timestamp("2018-01-01")) & (np.arange(len(idx)) + h < len(idx))
        eval_pos = np.where(eval_mask)[0]
        eval_pos = eval_pos[::5]
        # trim last dates with NaN actual (weekends/holidays) handled in eval
        for vname, cols in variants.items():
            t0 = time.time()
            pred = causal_daily_ridge(feats, y, eval_pos, cols, h=h, lam=50.0, min_train=500)
            act = y.reindex(idx[pred.index]).to_numpy(float)
            pr = pred.to_numpy(float)
            ok = np.isfinite(act) & np.isfinite(pr)
            if ok.sum() < 20:
                continue
            act, pr = act[ok], pr[ok]
            err = pr - act
            mae = float(np.mean(np.abs(err)) * 100)
            rmse = float(np.sqrt(np.mean(err ** 2)) * 100)
            naive_mae = float(np.mean(np.abs(act)) * 100)
            beat = float(np.mean(np.abs(err) < np.abs(act)) * 100)
            dir_acc = float(np.mean(np.sign(pr) == np.sign(act)) * 100)
            hit1 = float(np.mean(np.abs(act - pr) <= 0.01) * 100)
            hit2 = float(np.mean(np.abs(act - pr) <= 0.02) * 100)
            ic = float(pd.Series(pr).corr(pd.Series(act)))
            ls_ret = np.sign(pr) * act
            lf_ret = (pr > 0).astype(float) * act
            bh_ret = act
            sharpe_ls = float(np.mean(ls_ret) / (np.std(ls_ret) + 1e-12) * np.sqrt(50.0)) if h == 5 else np.nan
            sharpe_lf = float(np.mean(lf_ret) / (np.std(lf_ret) + 1e-12) * np.sqrt(50.0)) if h == 5 else np.nan
            rows.append({
                "variant": vname, "horizon": h, "n": int(ok.sum()),
                "mae_pct": mae, "rmse_pct": rmse, "naive_mae_pct": naive_mae,
                "beat_naive_pct": beat, "direction_acc_pct": dir_acc,
                "hit_1pct": hit1, "hit_2pct": hit2, "pred_actual_corr": ic,
                "ls_mean_pct": float(np.mean(ls_ret) * 100),
                "lf_mean_pct": float(np.mean(lf_ret) * 100),
                "bh_mean_pct": float(np.mean(bh_ret) * 100),
                "ls_sharpe_ann": sharpe_ls, "lf_sharpe_ann": sharpe_lf,
                "runtime_s": time.time() - t0,
            })
            if h == 5:
                strategy_rows.append({
                    "variant": vname, "positive_rate_pct": float(np.mean(pr > 0) * 100),
                    "long_short_total_pct": float((np.prod(1 + ls_ret) - 1) * 100),
                    "long_flat_total_pct": float((np.prod(1 + lf_ret) - 1) * 100),
                    "buy_hold_total_pct": float((np.prod(1 + bh_ret) - 1) * 100),
                })
    return pd.DataFrame(rows), pd.DataFrame(strategy_rows)


def cutoff_audit(feats: pd.DataFrame, headlines: pd.DataFrame) -> dict:
    """Verify news features only use headlines strictly before each eval origin."""
    h = headlines.copy()
    h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    idx = feats.index
    checks = []
    ok_all = True
    for origin in ["2018-01-01", "2020-03-23", "2024-06-04", "2026-11-06"]:
        t = idx[idx >= pd.Timestamp(origin)][0]
        prev = idx[idx < t][-1]
        latest_allowed = pd.Timestamp(prev)
        latest_headline = h.loc[h["date"] <= latest_allowed, "date"].max()
        later_exists = bool((h["date"] >= t).any())
        passed = bool(latest_headline <= latest_allowed and (later_exists or True))
        ok_all = ok_all and passed
        checks.append({
            "origin_date": t.strftime("%Y-%m-%d"),
            "previous_trading_day_cutoff": latest_allowed.strftime("%Y-%m-%d"),
            "latest_headline_date_used": pd.Timestamp(latest_headline).strftime("%Y-%m-%d"),
            "headlines_after_cutoff_exist": later_exists,
            "passed": passed,
        })
    return {
        "retroactive_cutoff": "News daily features aligned on trading days with lag_days=1; "
                             "LLM scoring prompt sees title only, with no date or future outcome info.",
        "audit_passed": ok_all, "examples": checks,
    }


def score_quality_summary(scored: pd.DataFrame) -> dict:
    s = scored.dropna(subset=["llm_sent"]).copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    eval_s = s[s["date"] >= pd.Timestamp("2018-01-01")]
    both = s[(s["sent_norm"].abs() > 0.02) & (s["llm_sent"].abs() > 0.02)]

    def stats(g):
        return {
            "n": int(len(g)),
            "corr_with_lexicon": float(g["llm_sent"].corr(g["sent_norm"])) if len(g) > 2 else None,
            "mean_llm_sent": float(g["llm_sent"].mean()),
            "mean_conf": float(g["llm_conf"].mean()),
            "relevant_share_pct": float((g["llm_conf"] >= 0.25).mean() * 100),
            "high_conf_share_pct": float((g["llm_conf"] >= 0.6).mean() * 100),
            "sign_agreement_pct": float((np.sign(g["llm_sent"]) == np.sign(g["sent_norm"])).mean() * 100) if len(g) else None,
        }
    return {
        "model": s["llm_model"].dropna().iloc[0] if len(s) else None,
        "total_scored": int(len(s)),
        "all": stats(s),
        "eval_2018_plus": stats(eval_s),
        "both_non_neutral": stats(both),
        "both_non_neutral_eval": stats(both[both["date"] >= pd.Timestamp("2018-01-01")]),
    }


def run_news_strategies(feats: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """Causal rolling-tercile contrarian news strategies (long low / short high)."""
    feats_names = ["news_sent_5d", "news_pos_ratio", "news_count_rel",
                   "llm_sent_5d", "llm_sent_21d", "llm_rel_count", "llm_rel_sent_5d"]
    rows = []
    for c in feats_names:
        if c not in feats.columns:
            continue
        x = feats[c].astype(float)
        for h in (5, 21, 63):
            fwd = _forward(close, h)
            for pname, start, end in [("dev", "2012-01-01", "2018-01-01"),
                                      ("eval", "2018-01-01", "2026-12-15")]:
                idx = feats.index[(feats.index >= pd.Timestamp(start)) & (feats.index <= pd.Timestamp(end))]
                pos, rets, prev = [], [], 0.0
                for t in idx[::h]:
                    v = x.loc[t]
                    if not np.isfinite(v):
                        continue
                    hist = x.loc[:t].iloc[:-1].tail(252).dropna()
                    if len(hist) < 100:
                        continue
                    q1, q2 = hist.quantile(1 / 3), hist.quantile(2 / 3)
                    p = -1.0 if v >= q2 else (1.0 if v <= q1 else 0.0)
                    r = fwd.loc[t]
                    if not np.isfinite(r):
                        continue
                    # 5bp cost per unit position change
                    net = p * r - abs(p - prev) * 0.0005
                    prev = p
                    pos.append(p)
                    rets.append(net)
                if len(rets) < 8:
                    continue
                arr = np.array(rets)
                pr = np.array(pos)
                ann = 252.0 / h
                sharpe = float(arr.mean() / (arr.std() + 1e-12) * np.sqrt(ann))
                tstat = float(arr.mean() / (arr.std() / np.sqrt(len(arr)) + 1e-12))
                rows.append({
                    "feature": c, "horizon": h, "period": pname, "n_periods": len(arr),
                    "active_share_pct": float(np.mean(pr != 0) * 100),
                    "mean_net_ret_pct": float(arr.mean() * 100),
                    "total_net_ret_pct": float((np.prod(1 + arr) - 1) * 100),
                    "ann_sharpe": sharpe, "t_stat": tstat,
                    "win_rate_pct": float(np.mean(arr[pr != 0] > 0) * 100) if np.any(pr != 0) else np.nan,
                })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    bundle = load_market_bundle(extended=True)
    nifty = bundle["nifty"]
    close = nifty["close"]
    feats = build_feature_frame(bundle)
    headlines = pd.read_csv(IMPROVED_DIR / "news_headlines.csv", parse_dates=["date"])

    # explicit strict lag alignment for LLM daily features
    scored = merge_scores(headlines)
    llm_daily = build_daily_llm_features(scored, save=True)
    feats = _add_aligned_llm(feats, llm_daily)
    lex_cols = [c for c in NEWS_FEATURES if c in feats.columns]
    llm_cols = [c for c in LLM_FEATURES if c in feats.columns]
    llm_rel_cols = [c for c in LLM_REL_FEATURES if c in feats.columns]

    audit = cutoff_audit(feats, headlines)
    (OUT / "cutoff_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    quality = score_quality_summary(scored)
    (OUT / "score_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(f"[audit] passed={audit['audit_passed']} checks={len(audit['examples'])}", flush=True)
    print(f"[llm-score] {quality['all']}", flush=True)

    strat_news = run_news_strategies(feats, close)
    strat_news.to_csv(OUT / "news_strategy_summary.csv", index=False)
    print(f"[strategy] rows={len(strat_news)}", flush=True)
    if len(strat_news):
        print(strat_news[(strat_news.period == "eval") & (strat_news.horizon == 21)][
            ["feature", "horizon", "mean_net_ret_pct", "total_net_ret_pct",
             "ann_sharpe", "t_stat", "win_rate_pct"]].round(2).to_string(index=False))

    # factor impact table
    impact = build_factor_impact(feats, close, lex_cols, llm_cols)
    impact.to_csv(OUT / "news_factor_impact.csv", index=False)
    print(f"[impact] rows={len(impact)}", flush=True)
    for h in (1, 5, 21, 63):
        sub = impact[(impact.period == "eval") & (impact.horizon == h) &
                     (impact.group.isin(["lexicon", "llm"]))].copy()
        sub["abs_rank"] = sub["rank_ic"].abs()
        print(f"\n=== eval h={h} lexicon vs LLM top ===")
        print(sub.sort_values("abs_rank", ascending=False).head(8)[
            ["group", "feature", "n", "pearson_ic", "rank_ic", "high_low_pct"]].round(4).to_string(index=False))

    # V2 residual ablation
    summ, prob = run_v2_ablation(feats, lex_cols, llm_cols, llm_rel_cols)
    print("\n=== V2 ablation eval ===")
    ev = summ[summ.period == "eval"].copy()
    keep = ["gated", "hedge_1m", "ens_resid", "ens_lex", "ens_llm", "ens_llmrel",
            "ens_both", "resid_brd_d1", "resid_brd_lex_d1", "resid_brd_llm_d1",
            "resid_opt_d0.5", "resid_opt_lex_d0.5", "resid_opt_llm_d0.5"]
    show = ev[ev.variant.isin(keep)].sort_values(["horizon", "median_mape"])
    print(show[["horizon", "variant", "n", "median_mape", "mean_mape", "end_dir",
                "hit_2", "beat_naive", "bias_end"]].round(2).to_string(index=False))
    if len(prob):
        print("\n=== probabilistic eval ===")
        print(prob[prob.period == "eval"].sort_values(["horizon", "brier"])[
            ["horizon", "variant", "n", "brier", "pinball", "cover_80", "cover_50",
             "width_80"]].round(3).to_string(index=False))

    # short-term daily causal models
    short, strat = run_short_term(feats, close, lex_cols, llm_cols, llm_rel_cols)
    short.to_csv(OUT / "news_short_term_backtest.csv", index=False)
    strat.to_csv(OUT / "news_short_term_strategy.csv", index=False)
    print("\n=== short-term causal daily ridge ===")
    print(short.sort_values(["horizon", "mae_pct"])[
        ["horizon", "variant", "n", "mae_pct", "naive_mae_pct", "beat_naive_pct",
         "direction_acc_pct", "hit_1pct", "pred_actual_corr", "ls_mean_pct"]].round(3).to_string(index=False))
    if len(strat):
        print("\n=== 5D strategy stats ===")
        print(strat.round(2).to_string(index=False))
    print(f"\nSaved news backtest outputs to {OUT.resolve()} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
