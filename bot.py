"""Thin entrypoint for daily BTC ETF + SOPR strategy Telegram bot."""

import argparse
import datetime
import html
import sys

import pandas as pd

from src.config import StrategyConfig, load_env_settings
from src.data.binance import fetch_btc_data
from src.data.farside import check_etf_freshness, fetch_farside_etf_data
from src.data.hyperliquid import fetch_hyperliquid_market_ctx, fetch_hyperliquid_position
from src.data.sentiment import fetch_fear_greed_index
from src.execution.ledger import append_ledger_row, generate_weekly_chart
from src.execution.state import load_state, save_state
from src.notify.telegram import (
    build_entry_signal_message,
    build_error_alert_message,
    build_exit_message,
    build_flat_message,
    build_holding_message,
    format_footer_blocks,
    format_stale_banner,
    format_streak_line,
    send_telegram_message,
    send_telegram_photo,
)
from src.strategy.indicators import calculate_ahr999, compute_indicators, get_etf_streak
from src.strategy.risk import check_sl_tp_triggers, reconcile_position_state
from src.strategy.signals import SignalType, evaluate_signal


if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def run_daily_bot(dry_run: bool = False, weekly: bool = False) -> None:
    print("=== 开始运行 BTC ETF + SOPR 每日策略机器人 ===")
    env = load_env_settings()
    cfg = StrategyConfig()

    df_btc = fetch_btc_data(limit=365)
    df_etf, etf_meta = fetch_farside_etf_data(
        cache_path="etf_cache.json",
        farside_proxy=env["farside_proxy"],
        max_abs_daily_m=cfg.etf_max_abs_daily_m,
        write_cache=not dry_run,
    )

    ahr_info = calculate_ahr999(df_btc)
    fng = fetch_fear_greed_index()
    hl_ctx = fetch_hyperliquid_market_ctx("BTC")

    df = compute_indicators(df_btc, df_etf, cfg)
    row_today = df.iloc[-1]
    row_prev = df.iloc[-2]

    dt_today = row_today["date"].strftime("%Y-%m-%d")
    dt_prev = row_prev["date"].strftime("%Y-%m-%d")
    close_today = float(row_today["close"])
    open_today = float(row_today["open"])
    high_today = float(row_today["high"])
    low_today = float(row_today["low"])

    freshness = check_etf_freshness(
        df_etf,
        ref_date=row_today["date"],
        max_stale_days=cfg.etf_max_stale_calendar_days,
    )

    if not df_etf.empty:
        latest_etf_row = df_etf.iloc[-1]
        latest_etf_date_iso = latest_etf_row["date"].strftime("%Y-%m-%d")
        latest_etf_date = latest_etf_row["date"].strftime("%m-%d")
        latest_etf_val = float(latest_etf_row["etf_flow"])
        etf_display_str = f"${latest_etf_val:+.1f}M ({latest_etf_date})"
    else:
        latest_etf_date_iso = ""
        etf_display_str = f"${float(row_prev['etf_flow']):+.1f}M (数据暂缺)"

    s_flow = float(row_prev["etf_flow"])
    s_sopr = float(row_prev["sopr_28ma"])
    s_atr = float(row_prev["atr_14"])
    s_vol20 = float(row_prev["vol_20"])
    vol_75th = float(row_prev["vol_75th"]) if pd.notna(row_prev["vol_75th"]) else float(df["vol_20"].tail(60).quantile(0.75))

    streak_info = get_etf_streak(df_etf)
    streak_line = format_streak_line(streak_info)
    stale_banner = format_stale_banner(freshness, etf_meta)
    footer_block = format_footer_blocks(fng, ahr_info, hl_ctx)

    hl_wallet = env["hyperliquid_wallet"]
    hl_pos = None
    if hl_wallet:
        print(f"正在查询 Hyperliquid 钱包持仓: {hl_wallet[:6]}...{hl_wallet[-4:]}")
        hl_pos = fetch_hyperliquid_position(hl_wallet)
        if hl_pos:
            print(f"Hyperliquid 真实持仓: {hl_pos['side']} | 开仓价: ${hl_pos['entry_price']:,.2f} | 数量: {hl_pos['szi']} BTC")

    state = load_state("trade_state.json")
    state, hl_err = reconcile_position_state(
        state=state,
        hl_pos=hl_pos,
        hl_wallet_configured=bool(hl_wallet),
        dt_today=dt_today,
        s_atr=s_atr,
        cfg=cfg,
        high_ref=max(float(row_prev["high"]), high_today),
        low_ref=min(float(row_prev["low"]), low_today),
    )

    if hl_err == "HL_API_ERROR":
        err_msg = "Hyperliquid 钱包 API 查询失败，为防止使用陈旧本地状态发出错误信号，本次运行已中止。"
        alert_html = build_error_alert_message(dt_today, err_msg)
        send_telegram_message(alert_html, env["tg_bot_token"], env["tg_chat_id"], dry_run=dry_run)
        raise RuntimeError(err_msg)

    decision = evaluate_signal(
        s_flow=s_flow,
        s_sopr=s_sopr,
        s_vol20=s_vol20,
        vol_75th=vol_75th,
        cfg=cfg,
        is_stale=freshness["is_stale"],
        hl_ctx=hl_ctx,
        s_ema20=float(row_prev["ema_20"]),
        s_ema50=float(row_prev["ema_50"]),
    )

    pos_state = int(state["pos_state"])
    entry_p = float(state["entry_price"])
    action_note = decision.sig_type.value

    if pos_state != 0:
        is_long = pos_state > 0
        sl_p = float(state["locked_sl"])
        tp_p = float(state["locked_tp"])
        entry_date = str(state.get("entry_date", "") or "")

        trig = check_sl_tp_triggers(state, row_prev, row_today, dt_prev, dt_today)
        if trig["exited"]:
            side_cn = "多头" if is_long else "空头"
            if trig["reason_type"] == "SL":
                exit_title = f"🚨 <b>Hyperliquid {side_cn}已触发止损！建议立即平仓</b>"
                action_note = f"EXIT_SL ({trig['trigger_day']})"
            else:
                exit_title = f"🎉 <b>Hyperliquid {side_cn}已触发止盈！建议立即平仓</b>"
                action_note = f"EXIT_TP ({trig['trigger_day']})"

            msg_html = build_exit_message(
                exit_title=exit_title,
                dt_today=dt_today,
                trigger_day=trig["trigger_day"],
                is_long=is_long,
                entry_p=entry_p,
                close_today=close_today,
                sl_p=sl_p,
                tp_p=tp_p,
                entry_date=entry_date,
                streak_line=streak_line,
                stale_banner=stale_banner,
                footer_block=footer_block,
            )
            send_telegram_message(msg_html, env["tg_bot_token"], env["tg_chat_id"], dry_run=dry_run)
            if not hl_pos:
                state.update(
                    {
                        "pos_state": 0,
                        "pos_weight": 0.0,
                        "entry_price": 0.0,
                        "locked_sl": 0.0,
                        "locked_tp": 0.0,
                        "sl_price": 0.0,
                        "tp_price": 0.0,
                        "entry_date": "",
                    }
                )
        else:
            pos_str = "多头 (LONG)" if is_long else "空头 (SHORT)"
            is_reversal = (is_long and decision.direction < 0) or (not is_long and decision.direction > 0)
            if decision.sig_type == SignalType.ZERO_FLOW:
                notice = "✅ 零流入日/低于阈值：不主动平仓，维持现有仓位与锁定止损。"
            elif decision.sig_type == SignalType.STALE_DATA:
                notice = "⚠️ <b>ETF 数据滞后</b>：维持现有锁定止损，暂不依据过期信号调仓。"
            elif decision.sig_type == SignalType.CONFLICT:
                if cfg.exit_on_conflict:
                    notice = "⚠️ <b>信号矛盾</b>：建议减仓至 ≤20% 或清仓！"
                else:
                    notice = "⚠️ <b>信号分歧</b>：不强平，保持现有锁定止损，暂不加仓。"
            elif is_reversal:
                notice = (
                    f"🚨 <b>信号发生反转</b>：建议先平掉旧{html.escape(pos_str)}，"
                    f"并反手 {html.escape(decision.action_str)}！"
                )
            else:
                notice = f"✅ 信号同向 (<code>{html.escape(decision.sig_type.value)}</code>)：继续持有，注意止损。"

            msg_html = build_holding_message(
                dt_today=dt_today,
                is_long=is_long,
                hl_pos=hl_pos,
                entry_p=entry_p,
                close_today=close_today,
                sl_p=sl_p,
                tp_p=tp_p,
                entry_date=entry_date,
                notice=notice,
                streak_line=streak_line,
                stale_banner=stale_banner,
                footer_block=footer_block,
            )
            send_telegram_message(msg_html, env["tg_bot_token"], env["tg_chat_id"], dry_run=dry_run)

            # In simulation mode (no HL wallet), flip local state on confirmed reversal
            if is_reversal and cfg.exit_on_reversal and not hl_pos:
                new_is_long = decision.direction > 0
                new_entry = open_today
                new_sl = new_entry - cfg.sl_atr_mult * s_atr if new_is_long else new_entry + cfg.sl_atr_mult * s_atr
                new_tp = new_entry + cfg.tp_atr_mult * s_atr if new_is_long else new_entry - cfg.tp_atr_mult * s_atr
                state.update(
                    {
                        "pos_state": 1 if new_is_long else -1,
                        "pos_weight": decision.target_weight,
                        "entry_price": new_entry,
                        "entry_atr": s_atr,
                        "entry_date": dt_today,
                        "locked_sl": new_sl,
                        "locked_tp": new_tp,
                        "sl_price": new_sl,
                        "tp_price": new_tp,
                        "peak_price": new_entry,
                        "trough_price": new_entry,
                        "breakeven_armed": False,
                    }
                )
                action_note = f"REVERSAL_TO_{'LONG' if new_is_long else 'SHORT'}"
    else:
        if decision.direction != 0:
            is_long = decision.direction > 0
            entry_p = open_today
            sl_p = entry_p - cfg.sl_atr_mult * s_atr if is_long else entry_p + cfg.sl_atr_mult * s_atr
            if cfg.enable_trailing_stop and cfg.disable_hard_tp_when_trailing:
                tp_p = 0.0
            else:
                tp_p = entry_p + cfg.tp_atr_mult * s_atr if is_long else entry_p - cfg.tp_atr_mult * s_atr

            if not hl_pos:
                state.update(
                    {
                        "pos_state": 1 if is_long else -1,
                        "pos_weight": decision.target_weight,
                        "entry_price": entry_p,
                        "entry_atr": s_atr,
                        "entry_date": dt_today,
                        "locked_sl": sl_p,
                        "locked_tp": tp_p,
                        "sl_price": sl_p,
                        "tp_price": tp_p,
                        "peak_price": entry_p,
                        "trough_price": entry_p,
                        "breakeven_armed": False,
                    }
                )

            msg_html = build_entry_signal_message(
                sig_type_str=decision.sig_type.value,
                dt_today=dt_today,
                is_long=is_long,
                action_str=decision.action_str,
                pos_rec_str=decision.pos_rec_str,
                entry_p=entry_p,
                sl_p=sl_p,
                tp_p=tp_p,
                etf_display_str=etf_display_str,
                s_sopr=s_sopr,
                notes=decision.notes,
                streak_line=streak_line,
                stale_banner=stale_banner,
                footer_block=footer_block,
            )
            send_telegram_message(msg_html, env["tg_bot_token"], env["tg_chat_id"], dry_run=dry_run)
        else:
            msg_html = build_flat_message(
                dt_today=dt_today,
                etf_display_str=etf_display_str,
                s_sopr=s_sopr,
                action_str=decision.action_str,
                pos_rec_str=decision.pos_rec_str,
                notes=decision.notes,
                streak_line=streak_line,
                stale_banner=stale_banner,
                footer_block=footer_block,
            )
            send_telegram_message(msg_html, env["tg_bot_token"], env["tg_chat_id"], dry_run=dry_run)

    # Persist updated state & ledger on live runs
    state["last_run_date"] = dt_today
    state["last_etf_date"] = latest_etf_date_iso
    if not dry_run:
        save_state(state, "trade_state.json")
        append_ledger_row(
            {
                "date": dt_today,
                "etf_date": latest_etf_date_iso,
                "etf_flow": round(s_flow, 2),
                "sopr_28ma": round(s_sopr, 6),
                "btc_open": round(open_today, 2),
                "btc_close": round(close_today, 2),
                "atr_14": round(s_atr, 2),
                "vol_20": round(s_vol20, 4),
                "signal": decision.sig_type.value,
                "pos_state": state["pos_state"],
                "entry_price": round(float(state["entry_price"]), 2),
                "locked_sl": round(float(state["locked_sl"]), 2),
                "locked_tp": round(float(state["locked_tp"]), 2),
                "hl_szi": state.get("hl_szi", 0.0),
                "hl_unrealized_pnl": round(float(state.get("hl_unrealized_pnl", 0.0) or 0.0), 2),
                "hl_account_value": round(float(state.get("hl_account_value", 0.0) or 0.0), 2),
                "funding_ann_pct": round(float(hl_ctx["funding_ann_pct"]), 2) if hl_ctx else "",
                "oi_usd_b": round(float(hl_ctx["oi_usd_b"]), 3) if hl_ctx else "",
                "fng_value": fng["value"] if fng else "",
                "ahr999": round(float(ahr_info["ahr_2026"]), 4) if ahr_info else "",
                "action_note": action_note,
            },
            path="data/ledger.csv",
        )

    is_sunday_utc = datetime.datetime.now(datetime.timezone.utc).weekday() == 6
    if weekly or (is_sunday_utc and not dry_run):
        chart_path = generate_weekly_chart(df_btc, df_etf, ledger_path="data/ledger.csv", out_path="data/weekly_report.png")
        if chart_path:
            caption = (
                f"📈 <b>Weekly Strategy Monitor</b>\n"
                f"Date: <code>{html.escape(dt_today)}</code> | BTC: <code>${close_today:,.2f}</code>"
            )
            send_telegram_photo(chart_path, caption, env["tg_bot_token"], env["tg_chat_id"], dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(description="BTC ETF + SOPR Daily Strategy Bot")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing state/ledger or sending live Telegram messages")
    parser.add_argument("--weekly", action="store_true", help="Generate and preview/send the weekly BTC + ETF chart")
    args = parser.parse_args()
    run_daily_bot(dry_run=args.dry_run, weekly=args.weekly)


if __name__ == "__main__":
    main()
