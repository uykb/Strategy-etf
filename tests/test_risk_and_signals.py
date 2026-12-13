import unittest
import pandas as pd

from src.config import StrategyConfig
from src.strategy.indicators import compute_indicators
from src.strategy.risk import (
    check_sl_tp_triggers,
    reconcile_position_state,
    update_dynamic_risk_levels,
)
from src.strategy.signals import SignalType, evaluate_signal


class TestRiskAndSignals(unittest.TestCase):
    def test_zero_flow_enum_and_noise_deadband(self):
        cfg = StrategyConfig(etf_flow_min_abs_m=30.0)
        d0 = evaluate_signal(s_flow=0.0, s_sopr=1.02, s_vol20=0.4, vol_75th=0.6, cfg=cfg)
        self.assertEqual(d0.sig_type, SignalType.ZERO_FLOW)
        self.assertEqual(d0.sig_type.value, "ZERO FLOW")

        d_noise = evaluate_signal(s_flow=25.0, s_sopr=1.02, s_vol20=0.4, vol_75th=0.6, cfg=cfg)
        self.assertEqual(d_noise.sig_type, SignalType.ZERO_FLOW)

        d_valid = evaluate_signal(s_flow=35.0, s_sopr=1.02, s_vol20=0.4, vol_75th=0.6, cfg=cfg)
        self.assertEqual(d_valid.sig_type, SignalType.LONG_STRONG)
        self.assertEqual(d_valid.direction, 1)

    def test_stale_data_blocks_new_entries(self):
        cfg = StrategyConfig()
        d = evaluate_signal(s_flow=500.0, s_sopr=1.03, s_vol20=0.4, vol_75th=0.6, cfg=cfg, is_stale=True)
        self.assertEqual(d.sig_type, SignalType.STALE_DATA)
        self.assertEqual(d.direction, 0)

    def test_compute_indicators_uses_fillna_zero_not_ffill(self):
        dates = pd.date_range("2026-12-01", periods=35, freq="D")
        df_btc = pd.DataFrame(
            {
                "date": dates,
                "open": [90000.0] * 35,
                "high": [91000.0] * 35,
                "low": [89000.0] * 35,
                "close": [90500.0] * 35,
                "volume": [1000.0] * 35,
            }
        )
        # Friday 2026-12-11 has +200M; Saturday 2026-12-12 missing in ETF table
        df_etf = pd.DataFrame([{"date": pd.Timestamp("2026-12-11"), "etf_flow": 200.0}])
        out = compute_indicators(df_btc, df_etf, StrategyConfig())
        fri_flow = out.loc[out["date"] == pd.Timestamp("2026-12-11"), "etf_flow"].iloc[0]
        sat_flow = out.loc[out["date"] == pd.Timestamp("2026-12-12"), "etf_flow"].iloc[0]
        self.assertAlmostEqual(fri_flow, 200.0)
        self.assertAlmostEqual(sat_flow, 0.0)

    def test_reconcile_locks_sl_tp_across_atr_changes_and_handles_api_error(self):
        cfg = StrategyConfig(sl_atr_mult=1.8, tp_atr_mult=3.0)
        hl_pos = {"has_position": True, "side": "LONG", "szi": 0.5, "entry_price": 90000.0, "unrealized_pnl": 100.0, "account_value": 10000.0}

        # Day 1 entry with ATR=1000 -> SL=88200, TP=93000
        s1, err1 = reconcile_position_state({}, hl_pos, True, "2026-12-10", s_atr=1000.0, cfg=cfg)
        self.assertIsNone(err1)
        self.assertAlmostEqual(s1["locked_sl"], 88200.0)
        self.assertAlmostEqual(s1["locked_tp"], 93000.0)

        # Day 2 same position, ATR doubles to 2500 -> SL/TP MUST stay locked!
        s2, err2 = reconcile_position_state(s1, hl_pos, True, "2026-12-11", s_atr=2500.0, cfg=cfg)
        self.assertIsNone(err2)
        self.assertAlmostEqual(s2["locked_sl"], 88200.0)
        self.assertAlmostEqual(s2["locked_tp"], 93000.0)
        self.assertEqual(s2["entry_date"], "2026-12-10")

        # Day 3 HL API returns None -> MUST return HL_API_ERROR and preserve state untouched
        s3, err3 = reconcile_position_state(s2, None, True, "2026-12-12", s_atr=2500.0, cfg=cfg)
        self.assertEqual(err3, "HL_API_ERROR")
        self.assertEqual(s3["pos_state"], 1)

    def test_check_sl_tp_triggers_catches_row_prev_wick_and_respects_entry_date(self):
        state = {"pos_state": 1, "locked_sl": 88000.0, "locked_tp": 95000.0, "entry_date": "2026-12-10"}
        row_prev = pd.Series({"high": 91000.0, "low": 87500.0})  # hit SL yesterday
        row_today = pd.Series({"high": 89500.0, "low": 88500.0})  # today didn't touch SL
        trig = check_sl_tp_triggers(state, row_prev, row_today, "2026-12-13", "2026-12-14")
        self.assertTrue(trig["exited"])
        self.assertEqual(trig["reason_type"], "SL")
        self.assertEqual(trig["trigger_day"], "2026-12-13")

        # If entered today (2026-12-14), yesterday's bar must NOT trigger exit
        state_new = {"pos_state": 1, "locked_sl": 88000.0, "locked_tp": 95000.0, "entry_date": "2026-12-14"}
        trig_new = check_sl_tp_triggers(state_new, row_prev, row_today, "2026-12-13", "2026-12-14")
        self.assertFalse(trig_new["exited"])

    def test_dynamic_risk_only_tightens_never_widens(self):
        cfg = StrategyConfig(sl_atr_mult=1.5, enable_breakeven=True, breakeven_trigger_r=1.5, enable_trailing_stop=True, trail_atr_mult=2.5)
        state = {
            "pos_state": 1,
            "entry_price": 90000.0,
            "entry_atr": 1000.0,
            "locked_sl": 88500.0,
            "peak_price": 90000.0,
            "breakeven_armed": False,
        }
        # Price surges to 93000 (+2R) -> arms breakeven & trailing (93000 - 2.5*1000 = 90500)
        s_up = update_dynamic_risk_levels(dict(state), high_ref=93000.0, low_ref=90000.0, current_atr=1000.0, cfg=cfg)
        self.assertTrue(s_up["breakeven_armed"])
        self.assertAlmostEqual(s_up["locked_sl"], 90500.0)

        # Next day ATR spikes to 3000 and price dips -> SL must NEVER drop below 90500
        s_spike = update_dynamic_risk_levels(dict(s_up), high_ref=91000.0, low_ref=90600.0, current_atr=3000.0, cfg=cfg)
        self.assertAlmostEqual(s_spike["locked_sl"], 90500.0)


if __name__ == "__main__":
    unittest.main()
