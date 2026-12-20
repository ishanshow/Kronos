"""Offline unit tests for V3 stock aggregation and Phase-3 alt data helpers."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from nifty_improve import alt_data as ad
from nifty_improve import stock_aggregation as sa
from nifty_improve import constituents as cons
from nifty_improve.features import feature_columns


def test_membership_reconstruction_counts_and_changes():
    if not cons.UNIVERSE_PATH.exists():
        pytest.skip("constituent universe cache not built")
    for d in ["2007-09-17", "2012-01-02", "2018-01-01", "2024-06-28", "2026-12-18"]:
        assert len(cons.membership_at(d)) == 50, d
    # mid-2025 membership should include Wipro/Eternal rather than BSE (added Sep 2026)
    m_2025 = cons.membership_at("2025-06-30")
    assert "BSE" not in m_2025
    assert "ETERNAL" in m_2025
    m_2026 = cons.membership_at("2026-12-18")
    assert "BSE" in m_2026 and "WIPRO" not in m_2026
    # Tata Motors PV (TMPV) should be a long-standing member
    assert "TMPV" in cons.membership_at("2008-01-02")


def test_feature_columns_include_new_groups():
    alt_cols = feature_columns(["alt_macro", "etf", "stockderiv", "opt2", "news2", "cbreadth", "alt"])
    for c in ["alt_usvix", "etf_nbees_flow21", "sfut_oi_chg_breadth",
              "opt2_gex_proxy", "news2_polarity", "cbreadth_eq_vs_cap_21",
              "stk_pred_ret_w"]:
        if c.startswith("stk_"):
            assert c in sa.STOCK_AGG_FEATURES
        else:
            assert c in alt_cols


def _make_bhavcopy_zip(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bhav.csv", df.to_csv(index=False))
    return buf.getvalue()


def test_parse_full_bhavcopy_both_formats():
    new = pd.DataFrame({
        "TckrSymb": ["AAA", "AAA", "AAA", "BBB", "BBB"],
        "FinInstrmTp": ["STF", "STO", "STO", "STF", "STO"],
        "XpryDt": ["2026-12-29"] * 5,
        "OptnTp": [np.nan, "CE", "PE", np.nan, "CE"],
        "StrkPric": [0.0, 100.0, 100.0, 0.0, 200.0],
        "ClsPric": [102.0, 5.0, 4.0, 198.0, 6.0],
        "SttlmPric": [102.0, 5.0, 4.0, 198.0, 6.0],
        "OpnIntrst": [1000, 500, 700, 800, 300],
        "ChngInOpnIntrst": [100, 20, 30, -50, 10],
        "TtlTradgVol": [50, 10, 20, 30, 5],
        "UndrlygPric": [100.0, 100.0, 100.0, 195.0, 195.0],
    })
    parsed = ad._parse_full_bhavcopy(_make_bhavcopy_zip(new))
    assert parsed is not None
    fut, opt = parsed
    assert len(fut) == 2 and len(opt) == 3
    rec, snap = ad._stock_deriv_from_parsed(pd.Timestamp("2026-12-18"), fut, opt,
                                            pd.DataFrame(), {})
    assert rec["sfut_avail"] == 1.0 and rec["sfut_n"] == 2.0
    assert abs(rec["sopt_pcr_oi"] - (700.0 / 800.0)) < 1e-9
    assert abs(rec["sfut_basis_med_ann"]) > 0
    assert len(snap) == 2

    old = pd.DataFrame({
        "INSTRUMENT": ["FUTSTK", "OPTSTK", "OPTSTK"],
        "SYMBOL": ["AAA", "AAA", "AAA"],
        "EXPIRY_DT": ["18-Dec-2026"] * 3,
        "STRIKE_PR": [0.0, 100.0, 100.0],
        "OPTION_TYP": ["", "CE", "PE"],
        "CLOSE": [101.0, 4.0, 5.0],
        "SETTLE_PR": [101.0, 4.0, 5.0],
        "OPEN_INT": [1000, 300, 600],
        "CHG_IN_OI": [10, 1, 2],
        "CONTRACTS": [10, 5, 6],
    })
    parsed_old = ad._parse_full_bhavcopy(_make_bhavcopy_zip(old))
    assert parsed_old is not None
    fut_o, opt_o = parsed_old
    assert len(fut_o) == 1 and "TckrSymb" in fut_o.columns
    assert len(opt_o) == 2 and set(opt_o["opt_type"]) == {"CE", "PE"}


def _synthetic_meta():
    return pd.DataFrame([
        {"symbol": "AAA", "ticker": "AAA.NS", "industry": "Financial Services",
         "float_shares": 100.0, "shares_outstanding": 100.0, "available": True,
         "current_member": True},
        {"symbol": "BBB", "ticker": "BBB.NS", "industry": "Information Technology",
         "float_shares": 100.0, "shares_outstanding": 100.0, "available": True,
         "current_member": True},
        {"symbol": "CCC", "ticker": "CCC.NS", "industry": "Services",
         "float_shares": 100.0, "shares_outstanding": 100.0, "available": True,
         "current_member": True},
    ])


def test_stock_aggregation_math(monkeypatch):
    meta = _synthetic_meta()
    idx = pd.bdate_range("2020-01-01", periods=40)
    close = pd.DataFrame({
        "AAA.NS": np.linspace(100, 120, len(idx)),
        "BBB.NS": np.linspace(200, 180, len(idx)),
        "CCC.NS": np.linspace(50, 55, len(idx)),
    }, index=idx)
    hist = pd.DataFrame([
        {"origin_date": "2020-01-15", "horizon": 21, "symbol": "AAA",
         "ticker": "AAA.NS", "origin_close": 107.0, "pred_end": 112.0,
         "pred_ret": 0.05},
        {"origin_date": "2020-01-15", "horizon": 21, "symbol": "BBB",
         "ticker": "BBB.NS", "origin_close": 192.0, "pred_end": 182.0,
         "pred_ret": -0.05},
    ])
    monkeypatch.setattr(sa, "load_history", lambda: hist)
    monkeypatch.setattr(sa, "build_universe_meta", lambda: meta)
    monkeypatch.setattr(sa, "load_current_weights", lambda: pd.DataFrame())
    monkeypatch.setattr(sa, "load_constituents_ohlcv", lambda: {"close": close})
    # point-in-time weights: AAA 60%, BBB 20%, CCC 20%
    monkeypatch.setattr(sa, "weights_at",
                        lambda origin: pd.Series({"AAA.NS": 0.6, "BBB.NS": 0.2, "CCC.NS": 0.2}))
    out = sa.aggregate_history(hist)
    assert len(out) == 1
    row = out.iloc[0]
    assert abs(row["stk_coverage"] - 0.8) < 1e-9
    exp_w = (0.6 * 0.05 + 0.2 * -0.05) / 0.8
    assert abs(row["stk_pred_ret_w"] - exp_w) < 1e-9
    assert abs(row["stk_pred_ret_eq"] - 0.0) < 1e-9
    assert abs(row["stk_pred_breadth"] - 0.5) < 1e-9
    assert abs(row["stk_contrib_fin"] - (0.6 / 0.8) * 0.05) < 1e-9
    assert abs(row["stk_contrib_it"] - (0.2 / 0.8) * -0.05) < 1e-9
    assert abs(row["stk_pred_disp"] - 0.05) < 1e-9
    for c in sa.STOCK_AGG_FEATURES:
        assert c in out.columns
