"""Centralized configuration for live bot and backtest engine."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class StrategyConfig:
    """Unified parameters shared by live execution and backtesting."""

    # Signal parameters (Phase 2 plateau-validated V2_RevOnly_30M_1.8_3.0)
    etf_flow_min_abs_m: float = 30.0
    etf_zscore_window: int = 20
    sopr_bull_thresh: float = 1.005
    sopr_bear_thresh: float = 0.995
    use_ema_trend_filter: bool = False

    # Volatility & ATR parameters
    atr_window: int = 14
    vol_window: int = 20
    vol_quantile_window: int = 60
    vol_high_quantile: float = 0.75

    # Risk & bracket parameters
    sl_atr_mult: float = 1.8
    tp_atr_mult: float = 3.0

    # Dynamic exit switches (validated in Phase 2)
    enable_breakeven: bool = False
    breakeven_trigger_r: float = 1.5
    enable_trailing_stop: bool = False
    trail_atr_mult: float = 2.5
    disable_hard_tp_when_trailing: bool = False
    enable_partial_tp: bool = False
    partial_tp_r: float = 2.0
    partial_tp_fraction: float = 0.5
    exit_on_reversal: bool = True
    exit_on_conflict: bool = False

    # Position sizing
    long_weight_normal: float = 0.70
    long_weight_high_vol: float = 0.40
    long_weight_weak: float = 0.40
    long_weight_weak_high_vol: float = 0.35
    short_weight_normal: float = -0.45
    short_weight_high_vol: float = -0.40
    short_weight_weak: float = -0.40
    short_weight_weak_high_vol: float = -0.35

    # Data safety guards
    etf_max_abs_daily_m: float = 5000.0
    etf_max_stale_calendar_days: int = 4


def load_env_settings() -> dict:
    """Load runtime credentials and proxy setting without polluting global proxy env."""
    raw_token = os.environ.get("TG_BOT_TOKEN", "").strip()
    if raw_token.lower().startswith("bot"):
        tg_bot_token = raw_token[3:].strip()
    else:
        tg_bot_token = raw_token

    return {
        "tg_bot_token": tg_bot_token,
        "tg_chat_id": os.environ.get("TG_CHAT_ID", "").strip(),
        "hyperliquid_wallet": os.environ.get("HYPERLIQUID_WALLET", "").strip(),
        "farside_proxy": os.environ.get("FARSIDE_PROXY", "").strip() or None,
    }
