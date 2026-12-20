"""Offline unit tests for the LLM sentiment scoring helpers."""
import numpy as np
import pandas as pd
import pytest

from nifty_improve.llm_sentiment import (
    LLM_FEATURES,
    _parse_scores,
    build_daily_llm_features,
    headline_id,
)


def test_parse_scores_valid_and_clipped():
    text = '{"0": [0.6, 0.8], "1": [-1.4, 2.0], "2": [0.0, 0.1]}'
    out = _parse_scores(text, 3)
    assert out[0] == (0.6, 0.8)
    assert out[1] == (-1.0, 1.0)
    assert out[2] == (0.0, 0.1)


def test_parse_scores_markdown_and_dict_shape():
    text = '```json\n{"0": {"score": -0.25, "confidence": 0.4}}\n```'
    out = _parse_scores(text, 1)
    assert out[0] == (-0.25, 0.4)


def test_parse_scores_rejects_garbage():
    with pytest.raises(ValueError):
        _parse_scores("not json at all", 2)
    with pytest.raises(ValueError):
        _parse_scores("[]", 1)


def test_headline_id_deterministic():
    a = headline_id("2024-01-02", "Nifty rises", "Source")
    b = headline_id(pd.Timestamp("2024-01-02"), "Nifty rises", "Source")
    c = headline_id("2024-01-02", "Nifty falls", "Source")
    assert a == b and a != c


def test_build_daily_llm_features_math():
    scored = pd.DataFrame({
        "date": pd.to_datetime([
            "2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03",
            "2024-01-03", "2024-01-04",
        ]),
        "title": ["a", "b", "c", "d", "e", "f"],
        "source": ["s"] * 6,
        "llm_sent": [0.5, -0.1, 0.0, 0.2, 0.2, 0.0],
        "llm_conf": [0.8, 0.1, 0.0, 0.5, 0.5, 0.2],
    })
    daily = build_daily_llm_features(scored, save=False)
    assert list(daily.columns) == LLM_FEATURES
    d1 = daily.loc[pd.Timestamp("2024-01-01")]
    assert abs(d1["llm_sent"] - 0.2) < 1e-9
    assert abs(d1["llm_rel_count"] - 1.0) < 1e-9  # only conf>=0.25 headline
    assert abs(daily.loc[pd.Timestamp("2024-01-03"), "llm_pos_ratio"] - 1.0) < 1e-9
    assert np.isfinite(daily["llm_sent_5d"].iloc[-1])
    assert daily.loc[pd.Timestamp("2024-01-04"), "llm_rel_count"] == 0.0
