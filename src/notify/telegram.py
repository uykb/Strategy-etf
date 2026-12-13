"""Telegram HTML notification sender with plain-text fallback retry and message builders."""

import html
import os
import re
from typing import Iterable, Optional

import requests


def _direct_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # Never send TG_BOT_TOKEN through third-party proxies
    return session


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def _join_sections(sections: Iterable[str]) -> str:
    """Join non-empty message sections with single blank lines (zero stray double blank lines)."""
    cleaned = []
    for sec in sections:
        if sec is None:
            continue
        lines = [line for line in str(sec).splitlines() if line.strip() != ""]
        if lines:
            cleaned.append("\n".join(lines))
    return "\n\n".join(cleaned)


def send_telegram_message(
    html_text: str,
    tg_bot_token: str,
    tg_chat_id: str,
    dry_run: bool = False,
    timeout: int = 10,
) -> bool:
    """
    Send HTML-formatted Telegram message.
    - If dry_run or missing credentials, prints locally (unless credentials missing in live run -> raises? No, keeps local debug friendly when dry_run=True).
    - On Telegram 400 parse failure, retries once as plain text.
    - Raises RuntimeError if delivery fails on live run so CI alerts visibly.
    """
    if dry_run or not tg_bot_token or not tg_chat_id:
        mode = "DRY-RUN" if dry_run else "LOCAL PREVIEW (no TG credentials)"
        print(f"=== Telegram {mode} ===")
        print(html_text)
        print("=== End Preview ===")
        return True

    url = f"https://api.telegram.org/bot{tg_bot_token}/sendMessage"
    session = _direct_session()

    payload_html = {"chat_id": tg_chat_id, "text": html_text, "parse_mode": "HTML"}
    res = session.post(url, json=payload_html, timeout=timeout)
    if res.status_code == 200:
        print("Telegram message sent successfully (HTML)!")
        return True

    print(f"Telegram HTML send failed ({res.status_code}): {res.text}. Retrying as plain text...")
    payload_plain = {"chat_id": tg_chat_id, "text": _strip_html(html_text)}
    res_retry = session.post(url, json=payload_plain, timeout=timeout)
    if res_retry.status_code == 200:
        print("Telegram message sent successfully (plain-text fallback)!")
        return True

    raise RuntimeError(
        f"Telegram delivery failed after plain-text retry. HTTP {res_retry.status_code}: {res_retry.text}"
    )


def send_telegram_photo(
    image_path: str,
    caption_html: str,
    tg_bot_token: str,
    tg_chat_id: str,
    dry_run: bool = False,
    timeout: int = 20,
) -> bool:
    """Send weekly PNG chart to Telegram with HTML caption (and plain-text fallback)."""
    if dry_run or not tg_bot_token or not tg_chat_id:
        print(f"=== Telegram PHOTO PREVIEW ({image_path}) ===")
        print(caption_html)
        return True

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Chart file not found: {image_path}")

    url = f"https://api.telegram.org/bot{tg_bot_token}/sendPhoto"
    session = _direct_session()

    with open(image_path, "rb") as img:
        res = session.post(
            url,
            data={"chat_id": tg_chat_id, "caption": caption_html, "parse_mode": "HTML"},
            files={"photo": img},
            timeout=timeout,
        )
    if res.status_code == 200:
        print("Telegram weekly chart sent successfully!")
        return True

    print(f"Telegram photo HTML caption failed ({res.status_code}): {res.text}. Retrying plain caption...")
    with open(image_path, "rb") as img:
        res_retry = session.post(
            url,
            data={"chat_id": tg_chat_id, "caption": _strip_html(caption_html)},
            files={"photo": img},
            timeout=timeout,
        )
    if res_retry.status_code == 200:
        print("Telegram weekly chart sent (plain caption fallback)!")
        return True

    raise RuntimeError(f"Telegram photo failed: HTTP {res_retry.status_code}: {res_retry.text}")


def format_footer_blocks(
    fng: Optional[dict],
    ahr_info: Optional[dict],
    hl_ctx: Optional[dict],
) -> str:
    """Build concise market context & valuation footer block in Telegram HTML."""
    lines = []
    if hl_ctx:
        lines.append(
            f"⚡ <b>HL 衍生品</b>: 费率 <code>{hl_ctx['funding_ann_pct']:+.1f}%/年</code>  "
            f"OI <code>${hl_ctx['oi_usd_b']:.2f}B</code>"
        )
    if fng:
        lines.append(
            f"🧭 <b>恐惧贪婪</b>: {fng['emoji']} <code>{fng['value']}</code>  {html.escape(str(fng['label']))}"
        )
    if ahr_info:
        lines.append(f"💡 <b>AHR999</b>: <code>{ahr_info['ahr_2026']:.4f}</code>  {html.escape(ahr_info['zone_2026'])}")
        lines.append(f"💰 <b>定投成本</b>: <code>${ahr_info['gm200']:,.2f}</code>")
    return "\n".join(lines)


def format_streak_line(streak_info: Optional[dict]) -> str:
    if not streak_info:
        return ""
    return (
        f"{streak_info['emoji']} <b>ETF 连续{html.escape(streak_info['direction'])}</b>: "
        f"<code>{streak_info['streak']}</code> 天  累计 <code>${streak_info['total']:+.1f}M</code>"
    )


def format_stale_banner(freshness: Optional[dict], etf_meta: Optional[dict]) -> str:
    if not freshness:
        return ""
    parts = []
    if freshness.get("is_stale"):
        lag = freshness.get("calendar_lag_days")
        latest = freshness.get("latest_date")
        latest_s = latest.strftime("%Y-%m-%d") if latest is not None else "未知"
        parts.append(f"⚠️ <b>数据滞后警告</b>: 最新 ETF 数据停留在 <code>{latest_s}</code> (滞后 {lag} 天)，已暂停新开仓")
    elif etf_meta and etf_meta.get("used_cache"):
        parts.append("ℹ️ <i>本次 Farside 在线抓取失败，已安全回退至本地缓存</i>")
    return "\n".join(parts)


def build_exit_message(
    exit_title: str,
    dt_today: str,
    trigger_day: str,
    is_long: bool,
    entry_p: float,
    close_today: float,
    sl_p: float,
    tp_p: float,
    entry_date: str,
    streak_line: str,
    stale_banner: str,
    footer_block: str,
) -> str:
    side_str = "多头 (LONG)" if is_long else "空头 (SHORT)"
    lock_note = f" (锁定自 {html.escape(entry_date)})" if entry_date else ""
    header = f"{exit_title}\n📅 <code>{html.escape(dt_today)}</code>  {side_str}  触发日 <code>{html.escape(trigger_day)}</code>"
    prices = (
        f"<b>💵 价格记录{lock_note}</b>\n"
        f"• 建仓参考价: <code>${entry_p:,.2f}</code>\n"
        f"• 当前价格:   <code>${close_today:,.2f}</code>\n"
        f"• 止损触发价: <code>${sl_p:,.2f}</code>\n"
        f"• 止盈目标价: <code>${tp_p:,.2f}</code>"
    )
    return _join_sections([header, stale_banner, prices, streak_line, footer_block])


def build_holding_message(
    dt_today: str,
    is_long: bool,
    hl_pos: Optional[dict],
    entry_p: float,
    close_today: float,
    sl_p: float,
    tp_p: float,
    entry_date: str,
    notice: str,
    streak_line: str,
    stale_banner: str,
    footer_block: str,
) -> str:
    pos_str = "多头 (LONG)" if is_long else "空头 (SHORT)"
    header = f"📊 <b>Hyperliquid 持仓监控</b>\n📅 <code>{html.escape(dt_today)}</code>  🔒 持有 <b>{pos_str}</b>"

    detail_lines = ["<b>💼 持仓详情</b>"]
    if hl_pos:
        detail_lines.append(
            f"• 真实持仓: <code>{hl_pos['szi']} BTC</code>  盈亏 <code>${hl_pos['unrealized_pnl']:+,.2f}</code>"
        )
    detail_lines.append(f"• 建仓参考价: <code>${entry_p:,.2f}</code>")
    detail_lines.append(f"• 当前价格:   <code>${close_today:,.2f}</code>")

    dist_sl = abs(close_today - sl_p) / max(close_today, 1e-9) * 100
    lock_tag = f" (锁定自 {html.escape(entry_date)})" if entry_date else ""
    bracket_lines = [
        f"<b>🎯 止损 / 止盈{lock_tag}</b>",
        f"• 止损线: <code>${sl_p:,.2f}</code>  距离 <code>{dist_sl:.2f}%</code>",
    ]
    if tp_p > 0:
        dist_tp = abs(close_today - tp_p) / max(close_today, 1e-9) * 100
        bracket_lines.append(f"• 止盈线: <code>${tp_p:,.2f}</code>  距离 <code>{dist_tp:.2f}%</code>")
    else:
        bracket_lines.append("• 止盈线: <i>动态移动止盈追踪中</i>")

    advice = f"<b>📝 操作建议</b>\n{notice}"
    return _join_sections([header, stale_banner, "\n".join(detail_lines), "\n".join(bracket_lines), advice, streak_line, footer_block])


def build_entry_signal_message(
    sig_type_str: str,
    dt_today: str,
    is_long: bool,
    action_str: str,
    pos_rec_str: str,
    entry_p: float,
    sl_p: float,
    tp_p: float,
    etf_display_str: str,
    s_sopr: float,
    notes: list[str],
    streak_line: str,
    stale_banner: str,
    footer_block: str,
) -> str:
    icon = "🚀" if is_long else "📉"
    header = f"{icon} <b>BTC ETF + SOPR 开仓信号</b>\n⚡ <code>{html.escape(sig_type_str)}</code>  📅 <code>{html.escape(dt_today)}</code>"
    plan_lines = [
        f"<b>{icon} 操作方案</b>",
        f"• 建议行动: <b>{html.escape(action_str)}</b>",
        f"• 推荐仓位: <code>{html.escape(pos_rec_str)}</code>",
        f"• 建仓参考价: <code>${entry_p:,.2f}</code>",
        f"• 初始止损: <code>${sl_p:,.2f}</code>",
    ]
    if tp_p > 0:
        plan_lines.append(f"• 目标止盈: <code>${tp_p:,.2f}</code>")
    else:
        plan_lines.append("• 止盈机制: <i>动态移动止盈追踪</i>")
    for note in notes:
        plan_lines.append(f"• {html.escape(note)}")

    market_lines = [
        "<b>📊 市场信号</b>",
        f"• ETF: <code>{html.escape(etf_display_str)}</code>  SOPR: <code>{s_sopr:.4f}</code>",
    ]
    if streak_line:
        market_lines.append(streak_line)

    return _join_sections([header, stale_banner, "\n".join(plan_lines), "\n".join(market_lines), footer_block])


def build_flat_message(
    dt_today: str,
    etf_display_str: str,
    s_sopr: float,
    action_str: str,
    pos_rec_str: str,
    notes: list[str],
    streak_line: str,
    stale_banner: str,
    footer_block: str,
) -> str:
    header = f"💤 <b>Hyperliquid 策略今日观望</b>\n📅 <code>{html.escape(dt_today)}</code>"
    market_lines = [
        "<b>📊 市场信号</b>",
        f"• ETF: <code>{html.escape(etf_display_str)}</code>",
        f"• SOPR 28MA: <code>{s_sopr:.4f}</code>",
    ]
    if streak_line:
        market_lines.append(streak_line)

    advice_lines = [
        "<b>📝 操作建议</b>",
        "当前无持仓，等待明确开仓信号。",
        f"{html.escape(action_str)}  <code>({html.escape(pos_rec_str)})</code>",
    ]
    for note in notes:
        advice_lines.append(f"• {html.escape(note)}")

    return _join_sections([header, stale_banner, "\n".join(market_lines), "\n".join(advice_lines), footer_block])


def build_error_alert_message(dt_today: str, err_msg: str) -> str:
    return _join_sections(
        [
            f"🚨 <b>Strategy-etf 运行告警</b>\n📅 <code>{html.escape(dt_today)}</code>",
            f"<b>错误详情</b>\n<code>{html.escape(err_msg)}</code>",
            "请检查 Hyperliquid API 或 GitHub Actions 运行日志，切勿依据旧本地状态操作。",
        ]
    )
