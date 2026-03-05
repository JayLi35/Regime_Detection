import yfinance as yf
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ── Config ──────────────────────────────────────────────────────────────────
TICKER = "NVDA"
START = "2015-01-01"
END = "2023-01-01"
LOOKBACK = 20             
N_REGIMES = 3
TRADING_DAYS = 252

# ── Download data ────────────────────────────────────────────────────────────
print(f"Downloading {TICKER} data from {START} to {END}...")
raw = yf.download(TICKER, start=START, end=END, auto_adjust=True)
data = pd.DataFrame()
data["Close"] = raw["Close"]
data["Daily_Return"] = data["Close"].pct_change()

# ── Feature engineering ───────────────────────────────────────────────────────
data["Rolling_Return"] = data["Daily_Return"].rolling(LOOKBACK).mean()
data["Rolling_Volatility"] = data["Daily_Return"].rolling(LOOKBACK).std()
features = data[["Rolling_Return", "Rolling_Volatility"]].dropna()

# ── Standardize Features -─────────────────────────────────────────────────────
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# ── K-Means Clustering ───────────────────────────────────────────────────────
kmeans = KMeans(n_clusters=N_REGIMES, random_state=42, n_init=10)
features["Cluster"] = kmeans.fit_predict(features_scaled)

# ── Label Regimes ─────────────────────────────────────────────────────────────
cluster_means = features.groupby("Cluster")["Rolling_Return"].mean()
sorted_clusters = cluster_means.sort_values().index.tolist()
regime_map = {sorted_clusters[0]: "Bear", sorted_clusters[1]: "Neutral", sorted_clusters[2]: "Bull"}
features["Regime"] = features["Cluster"].map(regime_map)
data = data.join(features[["Regime"]], how="left")