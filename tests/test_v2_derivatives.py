"""Offline unit tests for V2 derivatives and breadth helpers."""

import numpy as np
import pandas as pd

from nifty_improve.derivatives import bs_price, implied_vol, _standardize_bhavcopy
from nifty_improve.modeling import RidgeModel


def test_implied_vol_roundtrip():
    for is_call in (True, False):
        price = bs_price(100.0, 102.0 if is_call else 98.0, 0.1, 0.065, 0.22, is_call)
        iv = implied_vol(price, 100.0, 102.0 if is_call else 98.0, 0.1, 0.065, is_call)
        assert np.isclose(iv, 0.22, atol=1e-3)


def test_standardize_bhavcopy_new_format():
    raw = pd.DataFrame({
        "TckrSymb": ["NIFTY", "NIFTY", "NIFTY", "RELIANCE"],
        "FinInstrmTp": ["IDF", "IDO", "IDO", "STO"],
        "XpryDt": ["2026-11-03"] * 3 + ["2026-11-03"],
        "StrkPric": [0.0, 23000.0, 23000.0, 100.0],
        "OptnTp": [np.nan, "CE", "PE", "CE"],
        "ClsPric": [23100.0, 250.0, 180.0, 10.0],
        "SttlmPric": [23100.0, 250.0, 180.0, 10.0],
        "OpnPric": [23100.0, 250.0, 180.0, 10.0],
        "HghPric": [23100.0, 250.0, 180.0, 10.0],
        "LwPric": [23100.0, 250.0, 180.0, 10.0],
        "OpnIntrst": [1000, 5000, 7000, 100],
        "ChngInOpnIntrst": [10, 20, 30, 1],
        "TtlTradgVol": [500, 100, 200, 50],
        "TtlNbOfTxsExctd": [5, 3, 4, 1],
        "UndrlygPric": [23100.0] * 4,
    })
    out = _standardize_bhavcopy(raw, new_format=True)
    assert len(out) == 3
    assert set(out["kind"]) == {"FUT", "CE", "PE"}
    assert out["open_int"].sum() == 13000


def test_weighted_ridge_equal_weights():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
    y = 0.5 * df["a"].to_numpy() - 0.2 * df["b"].to_numpy() + rng.normal(scale=0.05, size=20)
    m1 = RidgeModel(lam=2.0).fit(df, y, ["a", "b"])
    m2 = RidgeModel(lam=2.0).fit(df, y, ["a", "b"], sample_weight=np.ones(20))
    assert np.allclose(m1.predict(df), m2.predict(df))
