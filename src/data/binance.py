"""Binance BTC/USDT daily OHLCV fetcher (strictly direct, no proxy)."""

import pandas as pd
import requests


BINANCE_KLINE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api-gcp.binance.com/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
    "https://api1.binance.com/api/v3/klines",
    "https://api2.binance.com/api/v3/klines",
    "https://api3.binance.com/api/v3/klines",
    "https://api4.binance.com/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
]

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "qav", "num_trades", "taker_base_vol", "taker_quote_vol", "ignore",
]


def fetch_btc_data(limit: int = 365, timeout: int = 10) -> pd.DataFrame:
    """Fetch BTC daily klines via direct requests without reading proxy env vars."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    session = requests.Session()
    session.trust_env = False  # Never inherit global HTTP_PROXY/HTTPS_PROXY

    data = None
    for base_url in BINANCE_KLINE_ENDPOINTS:
        symbol = "BTCUSD" if "binance.us" in base_url else "BTCUSDT"
        url = f"{base_url}?symbol={symbol}&interval=1d&limit={limit}"
        try:
            res = session.get(url, headers=headers, timeout=timeout)
            if res.status_code == 200:
                payload = res.json()
                if isinstance(payload, list) and len(payload) > 0:
                    data = payload
                    print(f"Successfully fetched BTC data ({len(payload)} bars) from {base_url}")
                    break
        except Exception as exc:
            print(f"Endpoint {base_url} failed ({exc}), trying next fallback...")

    if not data:
        raise RuntimeError("All Binance API fallback nodes failed. Unable to fetch BTC daily price data.")

    df = pd.DataFrame(data, columns=KLINE_COLUMNS)
    df["date"] = pd.to_datetime(pd.to_datetime(df["open_time"], unit="ms").dt.date)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df[["date", "open", "high", "low", "close", "volume"]].sort_values("date").reset_index(drop=True)
