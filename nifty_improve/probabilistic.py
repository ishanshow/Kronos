"""Probabilistic forecast engine built from V2 residual ensembles.

For a central forecast path and a horizon h, the engine models the distribution
of log returns using historical standardized model residuals:

    resid_i = log(actual_end / predicted_end)
    z_i     = resid_i / (vol21_i * sqrt(h_ref))
    r_sim   = r_center + z_i * vol21_now * sqrt(h)

The output includes return quantiles, probability of up moves, tail
probabilities, scenario probabilities, a probability distribution and quantile
paths.  A causal walk-forward evaluation computes Brier score, calibration
bins, interval coverage, and pinball/CRPS-like scores against a random-walk
climatology baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _clean_residual_frame(meta: pd.DataFrame, v2_forecasts: pd.DataFrame,
                          variant: str, horizon: int) -> pd.DataFrame:
    df = v2_forecasts[(v2_forecasts["variant"] == variant) &
                      (v2_forecasts["horizon"] == horizon)].copy()
    cols = ["forecast_id", "origin_date", "end_date", "origin_close", "actual_end",
            "r_actual", "vol21", "trend_regime", "vol_regime", "h"]
    m = meta[cols].copy()
    m["end_date"] = pd.to_datetime(m["end_date"])
    m["origin_date"] = pd.to_datetime(m["origin_date"])
    df = df.merge(m, on="forecast_id", suffixes=("", "_meta"))
    df["residual"] = -np.log(1.0 + df["end_err_pct"].astype(float) / 100.0)
    df["r_pred"] = df["r_actual"] - df["residual"]
    df["sigma_ref"] = np.maximum(df["vol21"].astype(float) * np.sqrt(horizon), 1e-5)
    df["z"] = df["residual"] / df["sigma_ref"]
    return df.sort_values("origin_date").reset_index(drop=True)


MODEL_WEIGHT = 0.25  # conservative mixture weight on model distribution vs climatology


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    cw = cw / cw[-1]
    return float(np.interp(q, cw, v))


def _mix_arrays(model: np.ndarray, clim: np.ndarray, w_model: float = MODEL_WEIGHT):
    model = model[np.isfinite(model)]
    clim = clim[np.isfinite(clim)]
    if len(model) == 0 and len(clim) == 0:
        return np.array([0.0]), np.array([1.0])
    if len(model) == 0:
        return clim, np.full(len(clim), 1.0 / len(clim))
    if len(clim) == 0:
        return model, np.full(len(model), 1.0 / len(model))
    vals = np.concatenate([model, clim])
    wts = np.concatenate([np.full(len(model), w_model / len(model)),
                          np.full(len(clim), (1.0 - w_model) / len(clim))])
    return vals, wts


def live_distribution(center_path: np.ndarray, dates: pd.DatetimeIndex,
                      origin_close: float, vol21: float, z_pool: np.ndarray,
                      clim_returns: np.ndarray | None = None,
                      model_weight: float = MODEL_WEIGHT,
                      quantiles=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)) -> dict:
    """Build a probabilistically calibrated distribution around a central path.

    The terminal return distribution is a conservative mixture: 25% model
    residual distribution around the central path + 75% unconditional
    historical h-day return distribution (climatology).  This prevents the
    weak directional model from producing overconfident probabilities.
    """
    center = np.asarray(center_path, dtype=float)
    h = len(center)
    z = np.asarray(z_pool, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) < 10:
        z = np.array([-1.28, -0.84, -0.52, 0.0, 0.52, 0.84, 1.28])
    r_center = float(np.log(center[-1] / origin_close))
    model_returns = r_center + z * max(vol21, 1e-5) * np.sqrt(h)
    if clim_returns is None or len(clim_returns) == 0:
        clim_returns = model_returns
    vals, wts = _mix_arrays(model_returns, np.asarray(clim_returns, dtype=float), model_weight)

    def wq(q):
        return _weighted_quantile(vals, wts, q)

    q_price = {f"p{int(q*100):02d}": float(origin_close * np.exp(wq(q))) for q in quantiles}
    q_ret = {f"p{int(q*100):02d}": float(np.expm1(wq(q)) * 100.0) for q in quantiles}
    q_z = {f"p{int(q*100):02d}": float(wq(q)) for q in quantiles}

    # path quantiles: interpolate each quantile's end log-offset with sqrt(t/h)
    log_offsets = {k: float(np.log(q_price[k] / center[-1])) for k in q_price}
    steps = np.arange(1, h + 1, dtype=float)
    paths = []
    for j, dt in enumerate(dates):
        t = steps[j]
        rec = {"date": pd.Timestamp(dt).strftime("%Y-%m-%d"), "central": float(center[j])}
        for key, off in log_offsets.items():
            # uncertainty grows with sqrt(time) while median drift follows path
            rec[key] = float(center[j] * np.exp(off * np.sqrt(t / h)))
        paths.append(rec)

    def prob(mask):
        return float(wts[mask].sum())

    p_up = prob(vals > 0.0)
    threshold = 0.02 * np.sqrt(h / 21.0)
    bull_mask = vals > np.log1p(threshold)
    bear_mask = vals < np.log1p(-threshold)
    p_bull = prob(bull_mask)
    p_bear = prob(bear_mask)
    p_base = max(0.0, 1.0 - p_bull - p_bear)
    simple = np.expm1(vals)
    p_move_2 = prob(np.abs(simple) > 0.02)
    p_move_5 = prob(np.abs(simple) > 0.05)
    expected_move = float(np.sum(np.abs(simple) * wts) * 100.0)
    exp_r = float(np.sum(vals * wts))
    exp_r2 = float(np.sum(vals ** 2 * wts))
    expected_vol = float(np.sqrt(max(exp_r2 - exp_r ** 2, 0.0)) * 100.0)

    ret_pct = simple * 100.0
    lo = _weighted_quantile(ret_pct, wts, 0.005)
    hi = _weighted_quantile(ret_pct, wts, 0.995)
    if hi <= lo:
        hi = lo + 0.1
    edges = np.linspace(lo, hi, 41)
    hist = np.zeros(40)
    bin_idx = np.clip(np.digitize(ret_pct, edges) - 1, 0, 39)
    for b, w in zip(bin_idx, wts):
        hist[b] += w
    distribution = [{"mid": float((edges[i] + edges[i + 1]) / 2.0),
                     "prob": float(hist[i])} for i in range(40)]

    return {
        "horizon_days": h,
        "origin_close": float(origin_close),
        "central_end": float(center[-1]),
        "median_end": float(q_price["p50"]),
        "expected_return_pct": float((q_price["p50"] / origin_close - 1.0) * 100.0),
        "central_return_pct": float((center[-1] / origin_close - 1.0) * 100.0),
        "prob_up": p_up,
        "prob_down": 1.0 - p_up,
        "threshold_pct": float(threshold * 100.0),
        "scenario_probs": {"bear": p_bear, "base": p_base, "bull": p_bull},
        "tails": {"move_gt_2pct": p_move_2, "move_gt_5pct": p_move_5,
                  "p_below_p10": 0.10, "p_above_p90": 0.10},
        "expected_abs_move_pct": expected_move,
        "expected_vol_pct": expected_vol,
        "quantiles_price": q_price,
        "quantiles_return_pct": q_ret,
        "quantile_z": q_z,
        "paths": paths,
        "distribution": distribution,
        "residual_n": int(len(z)),
        "model_weight": float(model_weight),
        "quantile_levels": [int(q * 100) for q in quantiles],
    }


def evaluate_probabilistic(meta: pd.DataFrame, v2_forecasts: pd.DataFrame,
                           variant: str, horizon: int, min_prior: int = 20) -> dict:
    """Causal walk-forward probability calibration on eval origins."""
    df = _clean_residual_frame(meta, v2_forecasts, variant, horizon)
    eval_df = df[df["period"] == "eval"].copy()
    records = []
    for i, row in eval_df.iterrows():
        prior = df[df["end_date"] <= row["origin_date"]]
        prior = prior[np.isfinite(prior["z"])]
        if len(prior) < min_prior:
            continue
        z = prior["z"].to_numpy(float)
        sig = max(float(row["vol21"]), 1e-5) * np.sqrt(horizon)
        r_center = float(row["r_pred"])
        model_sim = r_center + z * sig
        clim_sim = prior["r_actual"].to_numpy(float)
        sim, wts = _mix_arrays(model_sim, clim_sim, MODEL_WEIGHT)
        p_up = float(wts[sim > 0.0].sum())
        p10, p25, p50, p75, p90 = [_weighted_quantile(sim, wts, q) for q in (0.10, 0.25, 0.50, 0.75, 0.90)]
        act = float(row["r_actual"])
        # random-walk climatology baseline quantiles from prior actual returns
        base_q = np.quantile(prior["r_actual"].to_numpy(float), [0.10, 0.25, 0.50, 0.75, 0.90])
        base_rate = float(np.mean(prior["r_actual"].to_numpy(float) > 0.0))
        records.append({
            "origin_date": row["origin_date"],
            "actual": act, "p_up": p_up, "up": int(act > 0.0),
            "p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90,
            "cover_50": int(p25 <= act <= p75),
            "cover_80": int(p10 <= act <= p90),
            "base_q10": base_q[0], "base_q25": base_q[1], "base_q50": base_q[2],
            "base_q75": base_q[3], "base_q90": base_q[4],
            "base_rate": base_rate,
        })
    if not records:
        return {"n": 0}
    r = pd.DataFrame(records)

    def pinball(y, q_pred, tau):
        return float(np.mean(np.maximum(tau * (y - q_pred), (tau - 1.0) * (y - q_pred))))

    taus = [0.10, 0.25, 0.50, 0.75, 0.90]
    p_model = []
    p_base = []
    for tau in taus:
        key = f"p{int(tau*100):02d}"
        p_model.append(pinball(r["actual"], r[key], tau))
        p_base.append(pinball(r["actual"], r[f"base_q{int(tau*100):02d}"], tau))
    pinball_model = float(np.mean(p_model))
    pinball_base = float(np.mean(p_base))

    brier = float(np.mean((r["p_up"] - r["up"]) ** 2))
    brier_base = float(np.mean((r["base_rate"] - r["up"]) ** 2))

    # calibration bins (quantile bins over predicted probabilities)
    bins = []
    try:
        labels = pd.qcut(r["p_up"].rank(method="first"), 4, labels=False, duplicates="drop")
        for b in sorted(pd.unique(labels)):
            sub = r[labels == b]
            if len(sub) == 0:
                continue
            bins.append({
                "n": int(len(sub)),
                "predicted_prob_up": float(sub["p_up"].mean()),
                "actual_up_rate": float(sub["up"].mean()),
                "bin_min": float(sub["p_up"].min()),
                "bin_max": float(sub["p_up"].max()),
            })
    except Exception:
        pass
    ece = float(sum(abs(b["predicted_prob_up"] - b["actual_up_rate"]) * b["n"]
                    for b in bins) / max(len(r), 1))

    return {
        "variant": variant, "horizon": horizon, "n": int(len(r)),
        "brier": brier, "brier_climatology": brier_base,
        "brier_skill_score": float(1.0 - brier / brier_base) if brier_base > 0 else 0.0,
        "ece": ece,
        "coverage_50": float(r["cover_50"].mean() * 100.0),
        "coverage_80": float(r["cover_80"].mean() * 100.0),
        "pinball_model": pinball_model,
        "pinball_climatology": pinball_base,
        "pinball_skill_vs_climatology": float(1.0 - pinball_model / pinball_base)
        if pinball_base > 0 else 0.0,
        "calibration_bins": bins,
        "directional_accuracy": float(((r["p_up"] > 0.5).astype(int) == r["up"]).mean() * 100.0),
        "records": [
            {"origin_date": pd.Timestamp(x["origin_date"]).strftime("%Y-%m-%d"),
             "predicted_prob_up": float(x["p_up"]), "actual_up": int(x["up"]),
             "actual_return_pct": float((np.expm1(x["actual"])) * 100.0)}
            for _, x in r.iterrows()
        ],
    }
