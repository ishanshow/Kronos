"""Quick end-to-end check: load Kronos-small, forecast 120 bars from bundled test data."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from model import Kronos, KronosPredictor, KronosTokenizer

print("Loading tokenizer and model from Hugging Face...")
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

predictor = KronosPredictor(model, tokenizer, max_context=512)
print(f"Running on: {predictor.device}")

df = pd.read_csv("./tests/data/regression_input.csv")
df["timestamps"] = pd.to_datetime(df["timestamps"])

lookback = 400
pred_len = 120

x_df = df.loc[: lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
x_timestamp = df.loc[: lookback - 1, "timestamps"]
y_timestamp = df.loc[lookback : lookback + pred_len - 1, "timestamps"]

pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True,
)

print("\nForecasted Data Head:")
print(pred_df.head())

# Plot history vs forecast vs ground truth
fig, ax = plt.subplots(figsize=(10, 5))
hist = df.loc[: lookback - 1]
truth = df.loc[lookback : lookback + pred_len - 1]
ax.plot(hist["timestamps"], hist["close"], label="History", color="blue", linewidth=1.2)
ax.plot(truth["timestamps"], truth["close"], label="Ground Truth", color="gray", linewidth=1.2)
ax.plot(pred_df.index, pred_df["close"], label="Forecast", color="red", linewidth=1.5)
ax.set_ylabel("Close Price")
ax.legend(loc="lower left")
ax.grid(True)
plt.tight_layout()
plt.savefig("smoke_test.png", dpi=120)
print("\nSaved plot to smoke_test.png")
