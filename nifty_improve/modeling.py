"""Enhanced Kronos inference and causal meta-modeling utilities."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosPredictor, KronosTokenizer

FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ForecastConfig:
    context: int = 256
    temperature: float = 1.0
    top_p: float = 0.9
    sample_count: int = 10
    sample_aggregate: str = "median"
    seed: int = 42


class KronosForecaster:
    """Thin wrapper around KronosPredictor with aggregation and bands."""

    def __init__(self, model_id: str = "NeoQuasar/Kronos-base",
                 tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base",
                 device: str | None = None, max_context: int = 512):
        self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
        self.model = Kronos.from_pretrained(model_id)
        self.predictor = KronosPredictor(self.model, self.tokenizer,
                                         device=device, max_context=max_context)

    @property
    def device(self) -> str:
        return str(self.predictor.device)

    def predict_path(self, hist: pd.DataFrame, future_index: pd.DatetimeIndex,
                     config: ForecastConfig, return_bands: bool = False):
        """Forecast ``len(future_index)`` bars.

        Returns a DataFrame indexed by ``future_index``.  If ``return_bands``
        is True returns ``(path_df, bands_df)`` where ``bands_df`` has
        p10/p50/p90 close quantiles across the sampled paths.
        """
        set_seed(config.seed)
        x_df = hist[FEATURES]
        if return_bands:
            samples = self.predictor.predict(
                df=x_df,
                x_timestamp=hist.index.to_series(),
                y_timestamp=future_index.to_series(),
                pred_len=len(future_index),
                T=config.temperature,
                top_p=config.top_p,
                sample_count=config.sample_count,
                verbose=False,
                return_samples=True,
            )  # (sample_count, pred_len, 6)
            close_i = FEATURES.index("close")
            close_s = samples[:, :, close_i]  # (samples, horizon)
            mid = (np.median(close_s, axis=0) if config.sample_aggregate == "median"
                   else close_s.mean(axis=0))
            path_df = pd.DataFrame(samples.mean(axis=0), columns=FEATURES, index=future_index)
            path_df["close"] = mid
            bands = pd.DataFrame({
                "p10": np.quantile(close_s, 0.10, axis=0),
                "p50": np.median(close_s, axis=0),
                "p90": np.quantile(close_s, 0.90, axis=0),
                "mean": close_s.mean(axis=0),
                "std": close_s.std(axis=0),
            }, index=future_index)
            return path_df, bands

        out = self.predictor.predict(
            df=x_df,
            x_timestamp=hist.index.to_series(),
            y_timestamp=future_index.to_series(),
            pred_len=len(future_index),
            T=config.temperature,
            top_p=config.top_p,
            sample_count=config.sample_count,
            verbose=False,
            sample_aggregate=config.sample_aggregate,
        )
        return out


# --------------------------------------------------------------------------
# Path transforms (log-return space, same conventions as the original study)
# --------------------------------------------------------------------------
def ramp_adjust(pred: np.ndarray, origin_close: float, delta_end: float) -> np.ndarray:
    """Apply a linearly ramped log-return adjustment to a forecast path."""
    h = len(pred)
    lr = np.log(np.asarray(pred, dtype=float) / origin_close)
    ramp = np.arange(1, h + 1, dtype=float) / h
    return origin_close * np.exp(lr + delta_end * ramp)


def drift_path(origin_close: float, mu: float, h: int) -> np.ndarray:
    steps = np.arange(1, h + 1, dtype=float)
    return origin_close * np.exp(mu * steps)


def blend_drift(pred: np.ndarray, origin_close: float, w: float, mu: float) -> np.ndarray:
    return w * np.asarray(pred, dtype=float) + (1.0 - w) * drift_path(origin_close, mu, len(pred))


def blend_flat(pred: np.ndarray, origin_close: float, w: float) -> np.ndarray:
    return w * np.asarray(pred, dtype=float) + (1.0 - w) * origin_close


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def path_metrics(pred: np.ndarray, actual: np.ndarray, origin_close: float,
                 naive_mape: float | None = None) -> dict:
    pred = np.asarray(pred, dtype=float)
    actual = np.asarray(actual, dtype=float)
    mape = float(np.mean(np.abs(pred / actual - 1.0)) * 100.0)
    end_err = float(pred[-1] / actual[-1] - 1.0)
    if naive_mape is None:
        naive_mape = float(np.mean(np.abs(origin_close / actual - 1.0)) * 100.0)
    return {
        "mape": mape,
        "end_err_pct": end_err * 100.0,
        "end_dir_hit": int(np.sign(pred[-1] - origin_close) == np.sign(actual[-1] - origin_close)),
        "hit_2pct": int(abs(end_err) <= 0.02),
        "beat_naive": int(mape < naive_mape),
    }


def aggregate_metrics(df: pd.DataFrame, group_cols: Iterable[str]) -> pd.DataFrame:
    g = df.groupby(list(group_cols), observed=True).agg(
        n=("mape", "size"),
        median_mape=("mape", "median"),
        mean_mape=("mape", "mean"),
        end_dir=("end_dir_hit", "mean"),
        hit_2=("hit_2pct", "mean"),
        beat_naive=("beat_naive", "mean"),
        bias_end=("end_err_pct", "mean"),
    ).reset_index()
    for c in ["end_dir", "hit_2", "beat_naive"]:
        g[c] = g[c] * 100.0
    return g


# --------------------------------------------------------------------------
# Causal walk-forward ridge stack
# --------------------------------------------------------------------------
def _prep_x(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = df[cols].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


class RidgeModel:
    def __init__(self, lam: float = 5.0):
        self.lam = lam
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.cols_: list[str] | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray, cols: list[str],
            sample_weight: np.ndarray | None = None):
        X = _prep_x(df, cols)
        self.cols_ = list(cols)
        if sample_weight is None:
            w = np.ones(len(X), dtype=float)
        else:
            w = np.asarray(sample_weight, dtype=float)
            w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
            if w.sum() == 0:
                w = np.ones(len(X), dtype=float)
        w = w / w.mean()
        self.mu_ = np.average(X, axis=0, weights=w)
        var = np.average((X - self.mu_) ** 2, axis=0, weights=w)
        self.sd_ = np.sqrt(var) + 1e-9
        Xs = np.column_stack([np.ones(len(X)), (X - self.mu_) / self.sd_])
        reg = np.eye(Xs.shape[1]) * self.lam
        reg[0, 0] = 0.0
        Xw = Xs * w[:, None]
        self.beta_ = np.linalg.solve(Xw.T @ Xs + reg, Xw.T @ y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = _prep_x(df, self.cols_)
        Xs = np.column_stack([np.ones(len(X)), (X - self.mu_) / self.sd_])
        return Xs @ self.beta_

    def standardized_coefs(self) -> pd.Series:
        return pd.Series(self.beta_[1:], index=self.cols_)


def causal_walk_forward_ridge(meta: pd.DataFrame, cols: list[str],
                              lam: float = 5.0, min_train: int = 80,
                              per_horizon: bool = False,
                              target_col: str = "r_actual",
                              origin_col: str = "origin_date",
                              end_col: str = "end_date") -> pd.Series:
    """Walk-forward ridge prediction with strict causal training.

    For each forecast at origin date T, only prior forecasts whose **end date**
    is on or before T are used in training.  This removes the lookahead bias in
    a naive expanding window that includes forecasts whose future outcome is
    not yet known at T.
    """
    meta = meta.reset_index(drop=True)
    preds = pd.Series(np.nan, index=meta.index, dtype=float)
    origin = pd.to_datetime(meta[origin_col])
    end = pd.to_datetime(meta[end_col]) if end_col in meta.columns else origin
    for i in range(len(meta)):
        t = origin.iloc[i]
        h = meta["horizon"].iloc[i] if "horizon" in meta.columns else None
        mask = end <= t
        if per_horizon and h is not None and "horizon" in meta.columns:
            mask = mask & (meta["horizon"] == h)
        train_idx = meta.index[mask]
        if len(train_idx) < min_train:
            continue
        Xtr = meta.loc[train_idx]
        ytr = Xtr[target_col].to_numpy(dtype=float)
        model = RidgeModel(lam=lam).fit(Xtr, ytr, cols)
        preds.iloc[i] = float(model.predict(meta.iloc[[i]])[0])
    return preds
