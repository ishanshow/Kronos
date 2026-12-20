"""Unit tests for the Nifty improvement modules (offline)."""

import numpy as np
import pandas as pd

from nifty_improve.news import score_headline, build_daily_news_features
from nifty_improve.modeling import (
    blend_drift,
    causal_walk_forward_ridge,
    drift_path,
    path_metrics,
    ramp_adjust,
)


def test_sentiment_polarity():
    up = score_headline("Sensex surges 900 points as FII buying lifts Nifty to record high")
    down = score_headline("Nifty plunges 2% as FII selloff deepens, rupee hits record low")
    assert up["score"] > 0 and up["sent_norm"] > 0
    assert down["score"] < 0 and down["sent_norm"] < 0
    assert "fii_buy" in up["events"] or "fii_sell" in down["events"]


def test_sentiment_negation_and_phrases():
    s = score_headline("RBI cuts repo rate by 25 bps as inflation eases")
    assert s["score"] > 0 and "rate_cut" in s["events"]
    s2 = score_headline("Inflation rises sharply, rate hike fears weigh on markets")
    assert s2["score"] < 0 and "rate_hike" in s2["events"]
    flat = score_headline("Company announces quarterly results")
    assert flat["score"] == 0.0


def test_daily_news_features():
    items = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
        "title": ["Nifty surges to record high", "Sensex falls on FII selling",
                  "RBI cuts rates as inflation eases"],
        "score": [3.0, -2.0, 2.5],
        "sent_norm": [0.76, -0.56, 0.65],
        "pos_hits": [2, 0, 2],
        "neg_hits": [0, 2, 0],
        "events": ["", "fii_sell", "rate_cut|inflation_down"],
    })
    daily = build_daily_news_features(items, save=False)
    assert "news_sent" in daily.columns
    assert len(daily) >= 2
    assert daily.loc["2024-01-01", "news_count"] == 2


def test_path_transforms():
    oc = 100.0
    p = np.array([101.0, 102.0, 103.0])
    a = np.array([100.0, 101.0, 102.0])
    m = path_metrics(p, a, oc)
    assert m["mape"] > 0 and m["end_dir_hit"] == 1
    adjusted = ramp_adjust(p, oc, 0.05)
    assert np.isclose(adjusted[-1] / p[-1], np.exp(0.05))
    d = drift_path(oc, 0.001, 3)
    b = blend_drift(p, oc, 0.0, 0.001)
    assert np.allclose(b, d)


def test_causal_ridge_ignores_unrealized_forecasts():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=12)
    rows = []
    for k in range(12):
        rows.append({
            "origin_date": dates[k],
            # row 10's outcome is not known until after row 11's origin
            "end_date": dates[k] if k < 10 else dates[11] + pd.Timedelta(days=5),
            "horizon": 21,
            "x": float(k),
            "r_actual": float(rng.normal(0.01, 0.02)),
            "h": 21,
        })
    meta_a = pd.DataFrame(rows)
    meta_b = meta_a.copy()
    meta_b.loc[10, "r_actual"] = 100.0  # poison an unrealized forecast
    cols = ["x", "h"]
    pred_a = causal_walk_forward_ridge(meta_a, cols, lam=1.0, min_train=4)
    pred_b = causal_walk_forward_ridge(meta_b, cols, lam=1.0, min_train=4)
    assert np.isfinite(pred_a.iloc[10])
    assert np.isclose(pred_a.iloc[10], pred_b.iloc[10])
    assert np.isclose(pred_a.iloc[11], pred_b.iloc[11])
