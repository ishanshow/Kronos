"""Compare Kronos-small and Kronos-base on the Nifty 50 Jan-Aug 2026 backtest.

Each model is evaluated over several sampling seeds so the comparison is not
driven by one random path. Predictions use sample_count=5 averaged paths.
"""

import gc
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosPredictor, KronosTokenizer

DATA_PATH = Path("nifty_analysis/nifty50_jan_aug_2026.csv")
OUT_PATH = Path("nifty_analysis/model_comparison.csv")
SEEDS = [42, 43, 44]
FEATURES = ["open", "high", "low", "close", "volume", "amount"]
RUNS = [
    ("jun_aug", "2026-05-31", "2026-06-01"),
    ("jul_aug", "2026-06-30", "2026-07-01"),
]
MODELS = [
    ("Kronos-small", "NeoQuasar/Kronos-small"),
    ("Kronos-base", "NeoQuasar/Kronos-base"),
]
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-base"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def error_metrics(actual: pd.Series, pred: pd.Series, prev_close: float) -> dict:
    err = pred - actual
    prev = actual.shift(1)
    prev.iloc[0] = prev_close
    return {
        "MAPE (%)": float(np.mean(np.abs(err / actual)) * 100),
        "MAE (pts)": float(np.mean(np.abs(err))),
        "RMSE (pts)": float(np.sqrt(np.mean(err**2))),
        "Dir. acc (%)": float(np.mean(np.sign(actual - prev) == np.sign(pred - prev)) * 100),
        "End error (pts)": float(pred.iloc[-1] - actual.iloc[-1]),
    }


df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
df.index.name = "timestamps"
tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)

rows = []
for model_name, model_id in MODELS:
    print(f"\nLoading {model_name}...")
    model = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(model, tokenizer, max_context=512)

    for seed in SEEDS:
        for label, context_end, forecast_start in RUNS:
            hist = df.loc[:context_end]
            future = df.loc[forecast_start:]
            set_seed(seed)
            pred_df = predictor.predict(
                df=hist[FEATURES],
                x_timestamp=hist.index.to_series(),
                y_timestamp=future.index.to_series(),
                pred_len=len(future),
                T=1.0,
                top_p=0.9,
                sample_count=5,
                verbose=False,
            )
            metrics = error_metrics(
                future["close"], pred_df["close"], float(hist["close"].iloc[-1])
            )
            rows.append({"model": model_name, "seed": seed, "horizon": label, **metrics})
            print(f"  seed {seed} {label}: MAPE {metrics['MAPE (%)']:.2f}%  "
                  f"MAE {metrics['MAE (pts)']:.0f}  dir {metrics['Dir. acc (%)']:.1f}%")

    del predictor, model
    gc.collect()

results = pd.DataFrame(rows)
results.round(3).to_csv(OUT_PATH, index=False)

# Naive baseline for reference
naive_rows = []
for label, context_end, forecast_start in RUNS:
    hist = df.loc[:context_end]
    future = df.loc[forecast_start:]
    naive = pd.Series(float(hist["close"].iloc[-1]), index=future.index)
    naive_rows.append({
        "model": "Naive last close", "horizon": label,
        **error_metrics(future["close"], naive, float(hist["close"].iloc[-1])),
    })

summary = results.groupby(["model", "horizon"], sort=False).agg(
    {"MAPE (%)": "mean", "MAE (pts)": "mean", "RMSE (pts)": "mean",
     "Dir. acc (%)": "mean", "End error (pts)": "mean"}
).reset_index()
summary = pd.concat([summary, pd.DataFrame(naive_rows)], ignore_index=True)

print("\n=== Mean across seeds 42/43/44 (naive for reference) ===")
print(summary.round(2).to_string(index=False))
print(f"\nSaved per-seed results to {OUT_PATH.resolve()}")
