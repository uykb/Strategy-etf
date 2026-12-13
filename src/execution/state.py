"""Backward-compatible state persistence for trade_state.json."""

import json
import os


DEFAULT_STATE = {
    "pos_state": 0,
    "pos_weight": 0.0,
    "entry_price": 0.0,
    "sl_price": 0.0,
    "tp_price": 0.0,
    "locked_sl": 0.0,
    "locked_tp": 0.0,
    "entry_atr": 0.0,
    "entry_date": "",
    "peak_price": 0.0,
    "trough_price": 0.0,
    "breakeven_armed": False,
    "equity": 1000.0,
    "last_run_date": "",
    "last_etf_date": "",
    "hl_szi": 0.0,
    "hl_unrealized_pnl": 0.0,
    "hl_account_value": 0.0,
}


def load_state(path: str = "trade_state.json") -> dict:
    """Load persisted state and backfill any missing schema keys."""
    state = dict(DEFAULT_STATE)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception as exc:
            print(f"Warning: failed to load {path} ({exc}), using defaults.")
    return state


def save_state(state: dict, path: str = "trade_state.json") -> None:
    """Persist state cleanly to JSON."""
    merged = dict(DEFAULT_STATE)
    merged.update(state)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=4, ensure_ascii=False)
