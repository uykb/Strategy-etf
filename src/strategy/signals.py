"""Signal evaluation engine shared between live execution and backtests."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import pandas as pd

from src.config import StrategyConfig


class SignalType(str, Enum):
    ZERO_FLOW = "ZERO FLOW"
    LONG_STRONG = "LONG STRONG"
    LONG_WEAK = "LONG WEAK"
    SHORT_STRONG = "SHORT STRONG"
    SHORT_WEAK = "SHORT WEAK"
    CONFLICT = "CONFLICT"
    STALE_DATA = "STALE DATA"


@dataclass
class SignalDecision:
    sig_type: SignalType
    direction: int  # +1 long, -1 short, 0 flat/hold
    action_str: str
    pos_rec_str: str
    target_weight: float
    high_vol: bool
    notes: list[str] = field(default_factory=list)


def evaluate_signal(
    s_flow: float,
    s_sopr: float,
    s_vol20: float,
    vol_75th: float,
    cfg: Optional[StrategyConfig] = None,
    is_stale: bool = False,
    hl_ctx: Optional[dict] = None,
    s_ema20: Optional[float] = None,
    s_ema50: Optional[float] = None,
) -> SignalDecision:
    """Evaluate daily entry/monitoring signal from shifted (T-1) features."""
    cfg = cfg or StrategyConfig()
    high_vol = bool(pd.notna(s_vol20) and pd.notna(vol_75th) and s_vol20 > vol_75th)
    notes: list[str] = []

    if is_stale:
        return SignalDecision(
            sig_type=SignalType.STALE_DATA,
            direction=0,
            action_str="暂停新开仓（ETF 数据滞后）",
            pos_rec_str="0%",
            target_weight=0.0,
            high_vol=high_vol,
            notes=["ETF 数据超过容忍滞后天数，已熔断新开仓信号"],
        )

    if pd.isna(s_flow) or abs(float(s_flow)) <= cfg.etf_flow_min_abs_m:
        reason = "零流量/休市日" if pd.isna(s_flow) or float(s_flow) == 0.0 else f"流量低于降噪阈值 (±${cfg.etf_flow_min_abs_m:.0f}M)"
        return SignalDecision(
            sig_type=SignalType.ZERO_FLOW,
            direction=0,
            action_str="维持现有仓位不变",
            pos_rec_str="不变",
            target_weight=0.0,
            high_vol=high_vol,
            notes=[reason],
        )

    # Determine trend regime
    if cfg.use_ema_trend_filter and pd.notna(s_ema20) and pd.notna(s_ema50) and s_ema50 > 0:
        if s_ema20 > s_ema50 * 1.002:
            trend_state = "bull"
        elif s_ema20 < s_ema50 * 0.998:
            trend_state = "bear"
        else:
            trend_state = "neutral"
    else:
        if pd.isna(s_sopr):
            trend_state = "neutral"
        elif s_sopr > cfg.sopr_bull_thresh:
            trend_state = "bull"
        elif s_sopr < cfg.sopr_bear_thresh:
            trend_state = "bear"
        else:
            trend_state = "neutral"

    flow_val = float(s_flow)
    if flow_val > 0:
        if trend_state == "bull":
            w = cfg.long_weight_high_vol if high_vol else cfg.long_weight_normal
            pos_rec = f"{int(w * 100)}% (高波动率压缩)" if high_vol else f"60%-80% (建议 {int(w * 100)}%)"
            decision = SignalDecision(SignalType.LONG_STRONG, 1, "做多现货/永续", pos_rec, w, high_vol, notes)
        elif trend_state == "neutral":
            w = cfg.long_weight_weak_high_vol if high_vol else cfg.long_weight_weak
            pos_rec = f"{int(w * 100)}% (高波动率压缩)" if high_vol else "30%-50%"
            decision = SignalDecision(SignalType.LONG_WEAK, 1, "轻仓做多", pos_rec, w, high_vol, notes)
        else:
            decision = SignalDecision(SignalType.CONFLICT, 0, "观望/极轻仓", "≤20%", 0.0, high_vol, notes)
    else:
        if trend_state == "bear":
            w = cfg.short_weight_high_vol if high_vol else cfg.short_weight_normal
            pos_rec = (
                f"名义 {int(abs(w) * 100)}% 保证金 {int(abs(w) * 50)}% (高波动率压缩)"
                if high_vol
                else f"名义 {int(abs(w) * 100)}% 保证金 {int(abs(w) * 50)}%"
            )
            decision = SignalDecision(SignalType.SHORT_STRONG, -1, "做空 (2倍永续)", pos_rec, w, high_vol, notes)
        elif trend_state == "neutral":
            w = cfg.short_weight_weak_high_vol if high_vol else cfg.short_weight_weak
            pos_rec = (
                f"名义 {int(abs(w) * 100)}% 保证金 {int(abs(w) * 50)}% (高波动率压缩)"
                if high_vol
                else "名义 30%-50% 保证金 15%-25%"
            )
            decision = SignalDecision(SignalType.SHORT_WEAK, -1, "轻仓做空 (2倍永续)", pos_rec, w, high_vol, notes)
        else:
            decision = SignalDecision(SignalType.CONFLICT, 0, "观望/极轻仓", "≤20%", 0.0, high_vol, notes)

    if hl_ctx and decision.direction != 0:
        ann_funding = float(hl_ctx.get("funding_ann_pct", 0.0) or 0.0)
        if decision.direction > 0 and ann_funding > 40.0:
            decision.notes.append(f"⚠️ 资金费率偏高 ({ann_funding:+.1f}%/年)，谨防多头拥挤")
        elif decision.direction < 0 and ann_funding < -40.0:
            decision.notes.append(f"⚠️ 资金费率深度为负 ({ann_funding:+.1f}%/年)，谨防空头挤压")

    return decision
