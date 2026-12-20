"""Offline tests for the probabilistic Nifty forecast engine."""

import numpy as np
import pandas as pd

from nifty_improve.probabilistic import live_distribution


def test_live_distribution_ordered_and_valid():
    dates = pd.bdate_range("2026-01-05", periods=5)
    center = np.array([101.0, 101.5, 102.0, 102.2, 102.5])
    z = np.array([-1.5, -0.8, -0.3, 0.0, 0.4, 1.0, 1.8])
    clim = np.array([-0.08, -0.04, -0.01, 0.0, 0.02, 0.05, 0.09])
    out = live_distribution(center, dates, origin_close=100.0, vol21=0.01,
                            z_pool=z, clim_returns=clim)
    q = out["quantiles_price"]
    vals = [q[k] for k in ["p05", "p10", "p25", "p50", "p75", "p90", "p95"]]
    assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    assert 0.0 <= out["prob_up"] <= 1.0
    assert abs(sum(out["scenario_probs"].values()) - 1.0) < 1e-6
    assert len(out["paths"]) == 5
    assert all(p["p10"] <= p["p50"] <= p["p90"] for p in out["paths"])
    assert abs(out["model_weight"] - 0.25) < 1e-9
