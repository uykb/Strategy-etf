"""Position reconciliation, locked SL/TP brackets, trailing/breakeven logic, and multi-bar trigger checks."""

from typing import Optional, Tuple
import pandas as pd

from src.config import StrategyConfig


def _compute_initial_brackets(
    pos_state: int,
    entry_price: float,
    entry_atr: float,
    cfg: StrategyConfig,
) -> Tuple[float, float]:
    if pos_state > 0:
        sl = entry_price - cfg.sl_atr_mult * entry_atr
        tp = 0.0 if (cfg.enable_trailing_stop and cfg.disable_hard_tp_when_trailing) else entry_price + cfg.tp_atr_mult * entry_atr
    else:
        sl = entry_price + cfg.sl_atr_mult * entry_atr
        tp = 0.0 if (cfg.enable_trailing_stop and cfg.disable_hard_tp_when_trailing) else entry_price - cfg.tp_atr_mult * entry_atr
    return float(sl), float(tp)


def update_dynamic_risk_levels(
    state: dict,
    high_ref: float,
    low_ref: float,
    current_atr: float,
    cfg: StrategyConfig,
) -> dict:
    """
    Monotonically tighten SL (breakeven / Chandelier trailing) without ever widening risk.
    Safe no-op if enable_breakeven and enable_trailing_stop are both False.
    """
    pos_state = int(state.get("pos_state", 0) or 0)
    if pos_state == 0:
        return state

    entry_price = float(state.get("entry_price", 0.0) or 0.0)
    entry_atr = float(state.get("entry_atr", 0.0) or current_atr or 0.0)
    locked_sl = float(state.get("locked_sl", 0.0) or 0.0)
    if entry_price <= 0 or entry_atr <= 0 or locked_sl <= 0:
        return state

    risk_unit = cfg.sl_atr_mult * entry_atr
    peak = float(state.get("peak_price", 0.0) or entry_price)
    trough = float(state.get("trough_price", 0.0) or entry_price)

    if pos_state > 0:
        peak = max(peak, float(high_ref))
        state["peak_price"] = peak
        if cfg.enable_breakeven and not state.get("breakeven_armed", False):
            if peak >= entry_price + cfg.breakeven_trigger_r * risk_unit:
                locked_sl = max(locked_sl, entry_price)
                state["breakeven_armed"] = True
        if cfg.enable_trailing_stop:
            # Arm trailing stop either immediately or once breakeven threshold is reached
            if (not cfg.enable_breakeven) or state.get("breakeven_armed", False):
                trail_sl = peak - cfg.trail_atr_mult * current_atr
                locked_sl = max(locked_sl, trail_sl)
    else:
        trough = min(trough, float(low_ref))
        state["trough_price"] = trough
        if cfg.enable_breakeven and not state.get("breakeven_armed", False):
            if trough <= entry_price - cfg.breakeven_trigger_r * risk_unit:
                locked_sl = min(locked_sl, entry_price)
                state["breakeven_armed"] = True
        if cfg.enable_trailing_stop:
            if (not cfg.enable_breakeven) or state.get("breakeven_armed", False):
                trail_sl = trough + cfg.trail_atr_mult * current_atr
                locked_sl = min(locked_sl, trail_sl)

    state["locked_sl"] = float(locked_sl)
    state["sl_price"] = float(locked_sl)
    return state


def reconcile_position_state(
    state: dict,
    hl_pos: Optional[dict],
    hl_wallet_configured: bool,
    dt_today: str,
    s_atr: float,
    cfg: Optional[StrategyConfig] = None,
    high_ref: Optional[float] = None,
    low_ref: Optional[float] = None,
) -> Tuple[dict, Optional[str]]:
    """
    Reconcile live Hyperliquid position with persisted state while preserving locked entry SL/TP.
    Returns (updated_state, error_code).
    - If HL wallet is configured and API failed (hl_pos is None), returns HL_API_ERROR
      so caller NEVER falls back to stale local trade_state.json.
    """
    cfg = cfg or StrategyConfig()
    out = dict(state)

    if hl_wallet_configured and hl_pos is None:
        return out, "HL_API_ERROR"

    if hl_pos is not None:
        new_pos_state = 1 if hl_pos["side"] == "LONG" else (-1 if hl_pos["side"] == "SHORT" else 0)
        new_entry = float(hl_pos["entry_price"]) if new_pos_state != 0 else 0.0
        out["hl_szi"] = float(hl_pos.get("szi", 0.0) or 0.0)
        out["hl_unrealized_pnl"] = float(hl_pos.get("unrealized_pnl", 0.0) or 0.0)
        out["hl_account_value"] = float(hl_pos.get("account_value", 0.0) or 0.0)

        if new_pos_state == 0:
            out.update(
                {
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
                }
            )
            return out, None

        prev_entry = float(out.get("entry_price", 0.0) or 0.0)
        prev_locked_sl = float(out.get("locked_sl", 0.0) or 0.0)
        same_position = (
            int(out.get("pos_state", 0) or 0) == new_pos_state
            and prev_locked_sl > 0
            and prev_entry > 0
            and abs(new_entry - prev_entry) / max(new_entry, 1e-9) < 0.005
        )

        if not same_position:
            sl_p, tp_p = _compute_initial_brackets(new_pos_state, new_entry, float(s_atr), cfg)
            out.update(
                {
                    "pos_state": new_pos_state,
                    "entry_price": new_entry,
                    "entry_atr": float(s_atr),
                    "entry_date": dt_today,
                    "locked_sl": sl_p,
                    "locked_tp": tp_p,
                    "sl_price": sl_p,
                    "tp_price": tp_p,
                    "peak_price": new_entry,
                    "trough_price": new_entry,
                    "breakeven_armed": False,
                }
            )
        else:
            # Keep original locked SL/TP and entry_date intact; optionally tighten via dynamic risk
            if high_ref is not None and low_ref is not None:
                out = update_dynamic_risk_levels(out, high_ref, low_ref, float(s_atr), cfg)
    else:
        # Simulation mode (no HL wallet configured): backfill locked_sl/locked_tp if migrating legacy state
        pos_state = int(out.get("pos_state", 0) or 0)
        if pos_state != 0 and float(out.get("locked_sl", 0.0) or 0.0) <= 0:
            entry_p = float(out.get("entry_price", 0.0) or 0.0)
            legacy_sl = float(out.get("sl_price", 0.0) or 0.0)
            legacy_tp = float(out.get("tp_price", 0.0) or 0.0)
            if legacy_sl > 0:
                out["locked_sl"] = legacy_sl
                out["locked_tp"] = legacy_tp
                out["entry_atr"] = float(s_atr)
            elif entry_p > 0:
                sl_p, tp_p = _compute_initial_brackets(pos_state, entry_p, float(s_atr), cfg)
                out["locked_sl"] = sl_p
                out["locked_tp"] = tp_p
                out["sl_price"] = sl_p
                out["tp_price"] = tp_p
                out["entry_atr"] = float(s_atr)
        if pos_state != 0 and high_ref is not None and low_ref is not None:
            out = update_dynamic_risk_levels(out, high_ref, low_ref, float(s_atr), cfg)

    return out, None


def check_sl_tp_triggers(
    state: dict,
    row_prev: pd.Series,
    row_today: pd.Series,
    dt_prev: str,
    dt_today: str,
) -> dict:
    """
    Check locked SL/TP triggers across BOTH yesterday's completed bar (row_prev)
    and today's live bar (row_today) so intraday wicks in the 23.5h gap are never missed.
    """
    pos_state = int(state.get("pos_state", 0) or 0)
    if pos_state == 0:
        return {"exited": False, "reason_type": None, "trigger_day": None, "trigger_price": None}

    sl_p = float(state.get("locked_sl", 0.0) or state.get("sl_price", 0.0) or 0.0)
    tp_p = float(state.get("locked_tp", 0.0) or state.get("tp_price", 0.0) or 0.0)
    entry_date = str(state.get("entry_date", "") or "")
    is_long = pos_state > 0

    bars_to_check = []
    # Only check row_prev if position was already open on or before dt_prev
    if not entry_date or entry_date <= dt_prev:
        bars_to_check.append((dt_prev, row_prev))
    bars_to_check.append((dt_today, row_today))

    for bar_dt, bar in bars_to_check:
        hi = float(bar["high"])
        lo = float(bar["low"])
        if is_long:
            if sl_p > 0 and lo <= sl_p:
                return {"exited": True, "reason_type": "SL", "trigger_day": bar_dt, "trigger_price": sl_p}
            if tp_p > 0 and hi >= tp_p:
                return {"exited": True, "reason_type": "TP", "trigger_day": bar_dt, "trigger_price": tp_p}
        else:
            if sl_p > 0 and hi >= sl_p:
                return {"exited": True, "reason_type": "SL", "trigger_day": bar_dt, "trigger_price": sl_p}
            if tp_p > 0 and lo <= tp_p:
                return {"exited": True, "reason_type": "TP", "trigger_day": bar_dt, "trigger_price": tp_p}

    return {"exited": False, "reason_type": None, "trigger_day": None, "trigger_price": None}
