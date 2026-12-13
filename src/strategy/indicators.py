"""Shared technical, ETF flow, and valuation indicators for live bot and backtests."""

import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.config import StrategyConfig


def compute_indicators(
    df_btc: pd.DataFrame,
    df_etf: pd.DataFrame,
    cfg: Optional[StrategyConfig] = None,
) -> pd.DataFrame:
    """
    Merge BTC OHLCV with ETF flows and compute indicators cleanly.
    IMPORTANT: Missing ETF dates (weekends/holidays) are filled with 0.0 (never ffill),
    matching backtest semantics and preventing stale flows from repeating as fresh signals.
    """
    cfg = cfg or StrategyConfig()
    df = pd.merge(df_btc, df_etf[["date", "etf_flow"]], on="date", how="left")
    df["etf_flow"] = df["etf_flow"].fillna(0.0).astype(float)

    prev_close = df["close"].shift(1)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()),
    )
    df["tr"] = tr
    df["atr_14"] = tr.rolling(cfg.atr_window).mean()

    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()

    # Note: price-based cost-basis ratio (kept as 'sopr_28ma' for continuity)
    cost_basis = df["close"].ewm(span=28, adjust=False).mean()
    df["sopr_28ma"] = (df["close"] / cost_basis).rolling(28).mean()
    df["trend_ratio"] = df["sopr_28ma"]

    df["vol_20"] = df["close"].pct_change().rolling(cfg.vol_window).std() * np.sqrt(365)
    df["vol_75th"] = (
        df["vol_20"]
        .rolling(cfg.vol_quantile_window, min_periods=min(20, cfg.vol_quantile_window))
        .quantile(cfg.vol_high_quantile)
    )

    df["etf_flow_ema3"] = df["etf_flow"].ewm(span=3, adjust=False).mean()

    # Non-zero trading-day rolling absolute flow average & standardized Z-score
    def _nonzero_abs_mean(arr: np.ndarray) -> float:
        nz = np.abs(arr[arr != 0.0])
        return float(nz.mean()) if len(nz) > 0 else 0.0

    df["etf_flow_abs_ma20"] = df["etf_flow"].rolling(20, min_periods=5).apply(_nonzero_abs_mean, raw=True)
    df["etf_flow_zscore"] = np.where(
        df["etf_flow_abs_ma20"] > 0,
        df["etf_flow"] / df["etf_flow_abs_ma20"],
        0.0,
    )
    return df


def calculate_ahr999(df_btc: pd.DataFrame) -> Optional[dict]:
    """
    Calculate AHR999 hoarding index (display-only, not used in trading signals).
    Uses 2026 refitted parameters: slope = 5.64, intercept = 16.33.
    """
    if df_btc is None or len(df_btc) < 200:
        return None

    try:
        row_today = df_btc.iloc[-1]
        close_today = float(row_today["close"])
        date_val = row_today["date"]
        date_today = date_val.date() if hasattr(date_val, "date") else date_val

        close_200 = df_btc["close"].iloc[-200:].astype(float)
        gm200 = float(np.exp(np.log(close_200).mean()))

        genesis = datetime.date(2009, 1, 3)
        age_days = (date_today - genesis).days
        if age_days <= 0:
            return None

        log_age = np.log10(age_days)
        fit_2026 = 10 ** (5.64 * log_age - 16.33)
        ahr_2026 = (close_today / gm200) * (close_today / fit_2026)

        if ahr_2026 < 0.45:
            zone_str = "抄底区间 (<0.45)"
        elif ahr_2026 < 1.2:
            zone_str = "定投区间 (0.45~1.2)"
        else:
            zone_str = "止投区间 (≥1.2)"

        return {"ahr_2026": ahr_2026, "zone_2026": zone_str, "gm200": gm200}
    except Exception as exc:
        print(f"Error calculating AHR999: {exc}")
        return None


def get_etf_streak(df_etf: pd.DataFrame) -> Optional[dict]:
    """Count latest consecutive non-zero inflow/outflow trading days (>=2 days only)."""
    if df_etf is None or df_etf.empty:
        return None

    flows = df_etf[df_etf["etf_flow"] != 0]["etf_flow"].values
    if len(flows) == 0:
        return None

    last_sign = 1 if flows[-1] > 0 else -1
    streak = 1
    total = float(flows[-1])
    for i in range(len(flows) - 2, -1, -1):
        sign = 1 if flows[i] > 0 else -1
        if sign == last_sign:
            streak += 1
            total += float(flows[i])
        else:
            break

    if streak < 2:
        return None

    return {
        "streak": streak,
        "direction": "净流入" if last_sign > 0 else "净流出",
        "total": total,
        "emoji": "🟢" if last_sign > 0 else "🔴",
    }
