"""Nifty 50 Jan-Aug 2026 out-of-sample forecast with Kronos.

Run A: history Jan 1 - May 31, forecast Jun 1 - Aug 31.
Run B: history Jan 1 - Jun 30, forecast Jul 1 - Aug 31.

Both forecasts are compared with the actual Nifty 50 closes.
"""

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yfinance as yf

from model import Kronos, KronosPredictor, KronosTokenizer

SEED = 42

DATA_DIR = Path("nifty_analysis")
DATA_DIR.mkdir(exist_ok=True)

START = "2026-01-01"
END = "2026-09-01"
FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_nifty() -> pd.DataFrame:
    data_path = DATA_DIR / "nifty50_jan_aug_2026.csv"
    if data_path.exists():
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        df.index.name = "timestamps"
        return df
    raw = yf.download("^NSEI", start=START, end=END, auto_adjust=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
    df.index.name = "timestamps"
    df["amount"] = df["close"] * df["volume"]
    df = df.dropna()
    df.to_csv(data_path)
    return df


def error_metrics(actual: pd.Series, pred: pd.Series, prev_close: float) -> dict:
    err = pred - actual
    prev = actual.shift(1)
    prev.iloc[0] = prev_close
    actual_dir = np.sign(actual - prev)
    pred_dir = np.sign(pred - prev)
    return {
        "MAE (pts)": float(np.mean(np.abs(err))),
        "RMSE (pts)": float(np.sqrt(np.mean(err**2))),
        "MAPE (%)": float(np.mean(np.abs(err / actual)) * 100),
        "Dir. acc (%)": float(np.mean(actual_dir == pred_dir) * 100),
        "End error (pts)": float(pred.iloc[-1] - actual.iloc[-1]),
    }


def forecast(predictor, df, context_end, forecast_start, label):
    hist = df.loc[:context_end]
    future = df.loc[forecast_start:]
    x_df = hist[FEATURES]
    x_ts = hist.index.to_series()
    y_ts = future.index.to_series()

    set_seed(SEED)
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_ts,
        y_timestamp=y_ts,
        pred_len=len(y_ts),
        T=1.0,
        top_p=0.9,
        sample_count=5,
        verbose=True,
    )
    pred_df.to_csv(OUT_DIR / f"predictions_{label}.csv")

    actual_close = future["close"]
    pred_close = pred_df["close"]
    metrics = error_metrics(actual_close, pred_close, prev_close=float(hist["close"].iloc[-1]))

    # Naive baseline: carry the last observed close forward.
    naive = pd.Series(float(hist["close"].iloc[-1]), index=actual_close.index)
    naive_metrics = error_metrics(actual_close, naive, prev_close=float(hist["close"].iloc[-1]))

    print(f"\n=== {label}: {future.index[0].date()} -> {future.index[-1].date()} "
          f"({len(future)} trading days, context {len(hist)} days) ===")
    print(f"actual   : {actual_close.iloc[0]:.1f} -> {actual_close.iloc[-1]:.1f}")
    print(f"predicted: {pred_close.iloc[0]:.1f} -> {pred_close.iloc[-1]:.1f}")
    for k in metrics:
        print(f"  {k:<16} {metrics[k]:>10.2f}   (naive {naive_metrics[k]:.2f})")
    return future, pred_df, metrics, naive_metrics


parser = argparse.ArgumentParser(description="Backtest Kronos on Nifty 50 daily bars.")
parser.add_argument("--model", default="NeoQuasar/Kronos-base",
                    help="Hugging Face model id (default: Kronos-base, the largest released checkpoint)")
parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-base")
parser.add_argument("--out-dir", default=None,
                    help="Output directory (default: nifty_analysis/<model-name>)")
args = parser.parse_args()

MODEL_ID = args.model
TOKENIZER_ID = args.tokenizer
MODEL_NAME = MODEL_ID.split("/")[-1]
OUT_DIR = Path(args.out_dir) if args.out_dir else DATA_DIR / MODEL_NAME.lower()
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Fetching Nifty 50 data...")
df = load_nifty()
print(f"Loaded {len(df)} trading days: {df.index[0].date()} -> {df.index[-1].date()}")

print(f"\nLoading {MODEL_NAME} + tokenizer (CPU)...")
tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
model = Kronos.from_pretrained(MODEL_ID)
predictor = KronosPredictor(model, tokenizer, max_context=512)

future_a, pred_a, m_a, n_a = forecast(predictor, df, "2026-05-31", "2026-06-01", "jun_aug")
future_b, pred_b, m_b, n_b = forecast(predictor, df, "2026-06-30", "2026-07-01", "jul_aug")

# ----------------------------- chart -----------------------------
fig, axes = plt.subplots(
    3, 1, figsize=(13, 11),
    gridspec_kw={"height_ratios": [3, 1.2, 1.2]},
)
axes[1].sharex(axes[0])  # keep the two time-series panels aligned; scatter stays numeric

ax = axes[0]
ax.plot(df.index, df["close"], color="black", linewidth=1.6, label="Actual Nifty 50 close")
ax.plot(future_a.index, pred_a["close"], color="#e67e22", linewidth=2.0,
        label="Kronos forecast (Jun-Aug, from Jan-May)")
ax.plot(future_b.index, pred_b["close"], color="#1e8449", linewidth=2.0,
        label="Kronos forecast (Jul-Aug, from Jan-Jun)")
for d, c in [("2026-05-31", "#e67e22"), ("2026-06-30", "#1e8449")]:
    ax.axvline(pd.Timestamp(d), color=c, linestyle="--", linewidth=1.1, alpha=0.8)
ax.axvspan(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-09-01"),
           color="gold", alpha=0.10, label="Forecast window")
ax.set_title(f"{MODEL_NAME} vs Actual - Nifty 50 (Jan-Aug 2026)", fontsize=14, fontweight="bold")
ax.set_ylabel("Index level")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(future_a.index, pred_a["close"] - future_a["close"], color="#e67e22",
        linewidth=1.8, label="Forecast error (Jun-Aug)")
ax.plot(future_b.index, pred_b["close"] - future_b["close"], color="#1e8449",
        linewidth=1.8, label="Forecast error (Jul-Aug)")
ax.axhline(0, color="black", linewidth=1.0)
ax.set_ylabel("Pred - actual (pts)")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.25)

ax = axes[2]
ax.scatter(future_a["close"], pred_a["close"], color="#e67e22", s=28, label="Jun-Aug")
ax.scatter(future_b["close"], pred_b["close"], color="#1e8449", s=28, label="Jul-Aug")
lo = min(future_a["close"].min(), future_b["close"].min(), pred_a["close"].min(), pred_b["close"].min())
hi = max(future_a["close"].max(), future_b["close"].max(), pred_a["close"].max(), pred_b["close"].max())
ax.plot([lo, hi], [lo, hi], color="black", linestyle=":", linewidth=1.2, label="Perfect forecast")
ax.set_xlabel("Actual close")
ax.set_ylabel("Predicted close")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.25)

fig.tight_layout()
chart_path = OUT_DIR / "nifty_forecast.png"
fig.savefig(chart_path, dpi=150, bbox_inches="tight")
print(f"\nChart saved to {chart_path.resolve()}")

# ----------------------------- summary -----------------------------
summary = pd.DataFrame({"jun_aug": m_a, "naive_jun_aug": n_a,
                        "jul_aug": m_b, "naive_jul_aug": n_b})
summary.index.name = "metric"
summary.round(2).to_csv(OUT_DIR / "metrics.csv")
print("\nSummary (Kronos vs naive last-close baseline):")
print(summary.round(2).to_string())
