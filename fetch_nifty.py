import yfinance as yf
df = yf.download("^NSEI", start="2026-01-01", end="2026-09-01", auto_adjust=False, progress=False)
print(df.shape)
print(df.head(3))
print(df.tail(3))
print(df.columns.tolist())
df.to_csv("nifty50_2026_jan_aug.csv")
