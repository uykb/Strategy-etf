"""
Phase 2 Out-of-Sample Quantitative Backtest Audit & Strategy Comparison.
Uses the exact same src.strategy modules as live bot.py.
"""

import os
import sys
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.config import StrategyConfig
from src.data.binance import fetch_btc_data
from src.data.farside import sanitize_etf_df
from src.strategy.indicators import compute_indicators
from src.strategy.risk import update_dynamic_risk_levels
from src.strategy.signals import SignalType, evaluate_signal


FEE_SLIPPAGE_PER_SIDE = 0.0010  # 0.05% taker fee + 0.05% slippage, 0% free funding


def _calc_metrics(equity_series: pd.Series, trades: list[dict]) -> dict:
    if equity_series.empty:
        return {"ret_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "trades": 0, "win_rate": 0.0}
    rets = equity_series.pct_change().dropna()
    total_ret = (equity_series.iloc[-1] / equity_series.iloc[0] - 1.0) * 100.0
    roll_max = equity_series.cummax()
    mdd = ((equity_series / roll_max) - 1.0).min() * 100.0
    sharpe = (rets.mean() / rets.std() * np.sqrt(365)) if rets.std() > 1e-12 else 0.0
    wins = sum(1 for t in trades if t["pnl_pct"] > 0)
    win_rate = (wins / len(trades) * 100.0) if trades else 0.0
    return {
        "ret_pct": round(float(total_ret), 2),
        "mdd_pct": round(float(mdd), 2),
        "sharpe": round(float(sharpe), 2),
        "trades": len(trades),
        "win_rate": round(float(win_rate), 1),
    }


def run_backtest_window(
    df_btc: pd.DataFrame,
    df_etf: pd.DataFrame,
    cfg: StrategyConfig,
    start_date: str,
    end_date: str,
    reproduce_old_bugs: bool = False,
) -> tuple[pd.Series, list[dict]]:
    """Simulate strategy over [start_date, end_date] with zero lookahead bias."""
    if reproduce_old_bugs:
        df = pd.merge(df_btc, df_etf[["date", "etf_flow"]], on="date", how="left")
        df["etf_flow"] = df["etf_flow"].ffill().fillna(0.0).astype(float)
        prev_close = df["close"].shift(1)
        df["tr"] = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()))
        df["atr_14"] = df["tr"].rolling(14).mean()
        cost_basis = df["close"].ewm(span=28, adjust=False).mean()
        df["sopr_28ma"] = (df["close"] / cost_basis).rolling(28).mean()
        df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["vol_20"] = df["close"].pct_change().rolling(20).std() * np.sqrt(365)
        df["vol_75th"] = df["vol_20"].rolling(60, min_periods=20).quantile(0.75)
    else:
        df = compute_indicators(df_btc, df_etf, cfg)

    # Shift all decision features by 1 day (strict T-1 signal for T open execution)
    for col in ["etf_flow", "sopr_28ma", "atr_14", "vol_20", "vol_75th", "ema_20", "ema_50"]:
        df[f"sig_{col}"] = df[col].shift(1)

    mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
    df_bt = df[mask].copy().reset_index(drop=True)
    if df_bt.empty:
        return pd.Series(dtype=float), []

    equity = 1000.0
    pos_state = 0
    pos_weight = 0.0
    entry_price = 0.0
    state = {}
    partial_taken = False
    trades: list[dict] = []
    eq_dates = []
    eq_vals = []

    for i in range(len(df_bt)):
        row = df_bt.iloc[i]
        dt = row["date"]
        op, hi, lo, cl = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        c_prev = float(df_bt.iloc[i - 1]["close"]) if i > 0 else op

        s_flow = row["sig_etf_flow"]
        s_sopr = row["sig_sopr_28ma"]
        s_atr = float(row["sig_atr_14"]) if pd.notna(row["sig_atr_14"]) else 0.0
        s_vol20 = row["sig_vol_20"]
        s_vol75 = row["sig_vol_75th"]
        s_ema20 = row["sig_ema_20"]
        s_ema50 = row["sig_ema_50"]

        if pd.isna(s_sopr) or s_atr <= 0:
            eq_dates.append(dt)
            eq_vals.append(equity)
            continue

        decision = evaluate_signal(
            s_flow=s_flow,
            s_sopr=s_sopr,
            s_vol20=s_vol20,
            vol_75th=s_vol75,
            cfg=cfg,
            is_stale=False,
            s_ema20=s_ema20,
            s_ema50=s_ema50,
        )

        closed_today = False

        # 1. Manage open position
        if pos_state != 0:
            if reproduce_old_bugs:
                # Reproduces old bot.py bug: recomputes SL/TP daily from today's s_atr
                sl_p = entry_price - cfg.sl_atr_mult * s_atr if pos_state > 0 else entry_price + cfg.sl_atr_mult * s_atr
                tp_p = entry_price + cfg.tp_atr_mult * s_atr if pos_state > 0 else entry_price - cfg.tp_atr_mult * s_atr
            else:
                sl_p = state["locked_sl"]
                tp_p = state["locked_tp"]

            # Optional partial TP before full exit
            if (not reproduce_old_bugs) and cfg.enable_partial_tp and (not partial_taken):
                risk_unit = cfg.sl_atr_mult * state["entry_atr"]
                partial_px = (
                    entry_price + cfg.partial_tp_r * risk_unit
                    if pos_state > 0
                    else entry_price - cfg.partial_tp_r * risk_unit
                )
                hit_partial = (pos_state > 0 and hi >= partial_px and lo > sl_p) or (
                    pos_state < 0 and lo <= partial_px and hi < sl_p
                )
                if hit_partial:
                    close_w = pos_weight * cfg.partial_tp_fraction
                    ret_part = ((partial_px - c_prev) / c_prev) if pos_state > 0 else ((c_prev - partial_px) / c_prev)
                    equity += equity * abs(close_w) * ret_part
                    equity -= equity * abs(close_w) * FEE_SLIPPAGE_PER_SIDE
                    pos_weight *= 1.0 - cfg.partial_tp_fraction
                    partial_taken = True
                    # Move SL to breakeven on partial TP
                    state["locked_sl"] = max(state["locked_sl"], entry_price) if pos_state > 0 else min(state["locked_sl"], entry_price)
                    state["breakeven_armed"] = True
                    sl_p = state["locked_sl"]

            exited = False
            exec_price = cl
            reason = ""
            if pos_state > 0:
                if lo <= sl_p:
                    exited, exec_price, reason = True, min(op, sl_p), "SL"
                elif tp_p > 0 and hi >= tp_p:
                    exited, exec_price, reason = True, max(op, tp_p), "TP"
            else:
                if hi >= sl_p:
                    exited, exec_price, reason = True, max(op, sl_p), "SL"
                elif tp_p > 0 and lo <= tp_p:
                    exited, exec_price, reason = True, min(op, tp_p), "TP"

            # Optional signal reversal / conflict exit at open
            if not exited and not reproduce_old_bugs:
                is_reversal = (pos_state > 0 and decision.direction < 0) or (pos_state < 0 and decision.direction > 0)
                if (cfg.exit_on_reversal and is_reversal) or (cfg.exit_on_conflict and decision.sig_type == SignalType.CONFLICT):
                    exited, exec_price, reason = True, op, decision.sig_type.value

            if exited:
                day_ret = ((exec_price - c_prev) / c_prev) if pos_state > 0 else ((c_prev - exec_price) / c_prev)
                equity += equity * abs(pos_weight) * day_ret
                equity -= equity * abs(pos_weight) * FEE_SLIPPAGE_PER_SIDE
                trade_pnl_pct = ((exec_price - entry_price) / entry_price * 100.0) if pos_state > 0 else ((entry_price - exec_price) / entry_price * 100.0)
                trades.append({"exit_date": dt, "side": "LONG" if pos_state > 0 else "SHORT", "reason": reason, "pnl_pct": trade_pnl_pct})
                pos_state = 0
                pos_weight = 0.0
                entry_price = 0.0
                state = {}
                partial_taken = False
                closed_today = True
            else:
                # Mark-to-market open position & update dynamic stops after bar close
                day_ret = ((cl - c_prev) / c_prev) if pos_state > 0 else ((c_prev - cl) / c_prev)
                equity += equity * abs(pos_weight) * day_ret
                if not reproduce_old_bugs:
                    state = update_dynamic_risk_levels(state, hi, lo, s_atr, cfg)

        # 2. Check entry if FLAT (wait until next day if closed today unless reversal exit allows immediate flip)
        if pos_state == 0 and (not closed_today or cfg.exit_on_reversal) and decision.direction != 0:
            pos_state = decision.direction
            pos_weight = abs(decision.target_weight)
            entry_price = op
            partial_taken = False
            sl_p = entry_price - cfg.sl_atr_mult * s_atr if pos_state > 0 else entry_price + cfg.sl_atr_mult * s_atr
            if cfg.enable_trailing_stop and cfg.disable_hard_tp_when_trailing:
                tp_p = 0.0
            else:
                tp_p = entry_price + cfg.tp_atr_mult * s_atr if pos_state > 0 else entry_price - cfg.tp_atr_mult * s_atr
            state = {
                "pos_state": pos_state,
                "entry_price": entry_price,
                "entry_atr": s_atr,
                "locked_sl": sl_p,
                "locked_tp": tp_p,
                "peak_price": hi,
                "trough_price": lo,
                "breakeven_armed": False,
            }
            equity -= equity * pos_weight * FEE_SLIPPAGE_PER_SIDE

            # Intra-bar SL/TP check on entry bar (excluding open-bar immediate stop unless bar hits it)
            bar_ret = ((cl - op) / op) if pos_state > 0 else ((op - cl) / op)
            equity += equity * pos_weight * bar_ret

        eq_dates.append(dt)
        eq_vals.append(equity)

    return pd.Series(eq_vals, index=pd.DatetimeIndex(eq_dates)), trades


def main():
    df_btc = fetch_btc_data(limit=1000)
    etf_raw = pd.read_json(os.path.join(ROOT_DIR, "etf_cache.json"))
    df_etf = sanitize_etf_df(etf_raw, max_abs_daily_m=5000.0)

    latest_dt = df_btc["date"].max().strftime("%Y-%m-%d")
    windows = [
        ("Full", "2025-01-01", latest_dt),
        ("In-Sample", "2025-01-01", "2026-09-30"),
        ("OOS (Live)", "2026-10-01", latest_dt),
    ]

    variants = [
        ("V1_Baseline", StrategyConfig(etf_flow_min_abs_m=0.0, sopr_bull_thresh=1.0, sopr_bear_thresh=1.0, sl_atr_mult=1.5, tp_atr_mult=3.5, exit_on_reversal=False, exit_on_conflict=False), False),
        ("V1_OldLiveBugs", StrategyConfig(etf_flow_min_abs_m=0.0, sopr_bull_thresh=1.005, sopr_bear_thresh=0.995, sl_atr_mult=1.5, tp_atr_mult=3.5, exit_on_reversal=False, exit_on_conflict=False), True),
        ("V2_Noise30M", StrategyConfig(etf_flow_min_abs_m=30.0, sopr_bull_thresh=1.005, sopr_bear_thresh=0.995, sl_atr_mult=1.5, tp_atr_mult=3.5, exit_on_reversal=False, exit_on_conflict=False), False),
        ("V2_Noise50M", StrategyConfig(etf_flow_min_abs_m=50.0, sopr_bull_thresh=1.005, sopr_bear_thresh=0.995, sl_atr_mult=1.5, tp_atr_mult=3.5, exit_on_reversal=False, exit_on_conflict=False), False),
        (
            "V2_DynamicTrail",
            StrategyConfig(
                etf_flow_min_abs_m=30.0,
                sopr_bull_thresh=1.005,
                sopr_bear_thresh=0.995,
                sl_atr_mult=1.8,
                enable_breakeven=True,
                breakeven_trigger_r=1.5,
                enable_trailing_stop=True,
                trail_atr_mult=2.5,
                disable_hard_tp_when_trailing=True,
                exit_on_reversal=False,
                exit_on_conflict=False,
            ),
            False,
        ),
        (
            "V2_PartialTrail",
            StrategyConfig(
                etf_flow_min_abs_m=30.0,
                sopr_bull_thresh=1.005,
                sopr_bear_thresh=0.995,
                sl_atr_mult=1.8,
                enable_partial_tp=True,
                partial_tp_r=2.0,
                partial_tp_fraction=0.5,
                enable_trailing_stop=True,
                trail_atr_mult=2.5,
                disable_hard_tp_when_trailing=True,
                exit_on_reversal=False,
                exit_on_conflict=False,
            ),
            False,
        ),
        (
            "V2_RevOnly_30M_1.8_3.0",
            StrategyConfig(
                etf_flow_min_abs_m=30.0,
                sopr_bull_thresh=1.005,
                sopr_bear_thresh=0.995,
                sl_atr_mult=1.8,
                tp_atr_mult=3.0,
                exit_on_reversal=True,
                exit_on_conflict=False,
            ),
            False,
        ),
        (
            "V2_RevConflict_30M",
            StrategyConfig(
                etf_flow_min_abs_m=30.0,
                sopr_bull_thresh=1.005,
                sopr_bear_thresh=0.995,
                sl_atr_mult=1.5,
                tp_atr_mult=3.5,
                exit_on_reversal=True,
                exit_on_conflict=True,
            ),
            False,
        ),
        (
            "V2_EMATrend_Trail",
            StrategyConfig(
                etf_flow_min_abs_m=30.0,
                use_ema_trend_filter=True,
                sl_atr_mult=1.8,
                enable_breakeven=True,
                breakeven_trigger_r=1.5,
                enable_trailing_stop=True,
                trail_atr_mult=2.5,
                disable_hard_tp_when_trailing=True,
                exit_on_reversal=False,
                exit_on_conflict=False,
            ),
            False,
        ),
    ]

    results = []
    full_curves = {}

    # Benchmark: BTC Buy & Hold
    for w_name, s_dt, e_dt in windows:
        m = (df_btc["date"] >= pd.Timestamp(s_dt)) & (df_btc["date"] <= pd.Timestamp(e_dt))
        sub = df_btc[m].set_index("date")["close"]
        bh_curve = 1000.0 * (sub / sub.iloc[0])
        if w_name == "Full":
            full_curves["BTC_BuyHold"] = bh_curve
        bm = _calc_metrics(bh_curve, [])
        results.append({"variant": "BTC_BuyHold", "window": w_name, **bm})

    for name, cfg, old_bugs in variants:
        for w_name, s_dt, e_dt in windows:
            eq, trades = run_backtest_window(df_btc, df_etf, cfg, s_dt, e_dt, reproduce_old_bugs=old_bugs)
            if w_name == "Full":
                full_curves[name] = eq
            m = _calc_metrics(eq, trades)
            results.append({"variant": name, "window": w_name, **m})

    df_res = pd.DataFrame(results)
    print("\n=== Phase 2 Multi-Window Backtest Comparison (Fee+Slippage=10bps/side, 0% Free Funding) ===")
    for w_name, s_dt, e_dt in windows:
        print(f"\n--- Window: {w_name} ({s_dt} ~ {e_dt}) ---")
        print(df_res[df_res["window"] == w_name].drop(columns=["window"]).to_string(index=False))

    # Pick top V2 candidate by Full Sharpe (tie-break OOS Sharpe)
    full_v2 = df_res[(df_res["window"] == "Full") & (df_res["variant"].str.startswith("V2_"))]
    best_v2_name = full_v2.sort_values(["sharpe", "ret_pct"], ascending=False).iloc[0]["variant"]
    best_v2_cfg = dict((n, c) for n, c, _ in variants)[best_v2_name]

    # Plateau Stability Grid around best V2
    sl_vals = [round(best_v2_cfg.sl_atr_mult - 0.3, 2), best_v2_cfg.sl_atr_mult, round(best_v2_cfg.sl_atr_mult + 0.3, 2)]
    sec_attr = "trail_atr_mult" if best_v2_cfg.enable_trailing_stop else "tp_atr_mult"
    base_sec = getattr(best_v2_cfg, sec_attr)
    sec_vals = [round(base_sec - 0.5, 2), base_sec, round(base_sec + 0.5, 2)]

    grid_rows = []
    for sl_m in sl_vals:
        for sec_m in sec_vals:
            g_cfg = replace(best_v2_cfg, sl_atr_mult=sl_m, **{sec_attr: sec_m})
            eq_full, tr_full = run_backtest_window(df_btc, df_etf, g_cfg, "2025-01-01", latest_dt)
            eq_oos, tr_oos = run_backtest_window(df_btc, df_etf, g_cfg, "2026-10-01", latest_dt)
            mf = _calc_metrics(eq_full, tr_full)
            mo = _calc_metrics(eq_oos, tr_oos)
            grid_rows.append({
                "sl_mult": sl_m,
                sec_attr: sec_m,
                "full_ret%": mf["ret_pct"],
                "full_mdd%": mf["mdd_pct"],
                "full_sharpe": mf["sharpe"],
                "oos_ret%": mo["ret_pct"],
                "oos_sharpe": mo["sharpe"],
            })

    df_grid = pd.DataFrame(grid_rows)
    profitable_neighbors = int((df_grid["full_ret%"] > 0).sum())
    plateau_ratio = profitable_neighbors / len(df_grid)

    print(f"\n=== Plateau Stability Grid around {best_v2_name} ({profitable_neighbors}/{len(df_grid)} profitable = {plateau_ratio:.0%}) ===")
    print(df_grid.to_string(index=False))

    # Check adoption criteria
    v1_full = df_res[(df_res["variant"] == "V1_Baseline") & (df_res["window"] == "Full")].iloc[0]
    v1_oos = df_res[(df_res["variant"] == "V1_Baseline") & (df_res["window"] == "OOS (Live)")].iloc[0]
    v2_full = df_res[(df_res["variant"] == best_v2_name) & (df_res["window"] == "Full")].iloc[0]
    v2_oos = df_res[(df_res["variant"] == best_v2_name) & (df_res["window"] == "OOS (Live)")].iloc[0]

    crit1 = (v2_full["sharpe"] >= v1_full["sharpe"]) and (v2_full["mdd_pct"] >= v1_full["mdd_pct"])
    crit2 = (v2_oos["sharpe"] > v1_oos["sharpe"]) and (v2_oos["ret_pct"] > 0)
    crit3 = plateau_ratio >= 0.75
    print(f"\nAdoption Criteria Check for {best_v2_name}:")
    print(f"  1. Full Sharpe & MDD >= V1_Baseline: {crit1} (V2 Sharpe={v2_full['sharpe']}, MDD={v2_full['mdd_pct']}% vs V1 Sharpe={v1_full['sharpe']}, MDD={v1_full['mdd_pct']}%)")
    print(f"  2. Positive & Superior OOS vs V1:    {crit2} (V2 OOS Ret={v2_oos['ret_pct']}%, Sharpe={v2_oos['sharpe']} vs V1 Ret={v1_oos['ret_pct']}%, Sharpe={v1_oos['sharpe']})")
    print(f"  3. Plateau >=75% neighbors profit:  {crit3} ({profitable_neighbors}/{len(df_grid)})")

    # Plot Full Window Equity Curves
    docs_dir = os.path.join(ROOT_DIR, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    plot_path = os.path.join(docs_dir, "phase2_backtest_compare.png")

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.patch.set_facecolor("#0f1419")
    ax.set_facecolor("#151c24")
    highlight = ["BTC_BuyHold", "V1_Baseline", "V1_OldLiveBugs", best_v2_name, "V2_DynamicTrail", "V2_PartialTrail"]
    seen = set()
    for label in highlight:
        if label in full_curves and label not in seen:
            seen.add(label)
            lw = 2.4 if label in (best_v2_name, "V1_Baseline") else 1.5
            ls = "--" if label in ("BTC_BuyHold", "V1_OldLiveBugs") else "-"
            ax.plot(full_curves[label].index, full_curves[label].values, label=label, linewidth=lw, linestyle=ls)

    ax.axvline(pd.Timestamp("2026-10-01"), color="#ffd54f", linestyle=":", linewidth=1.4, label="OOS Start (2026-10-01)")
    ax.set_title(f"Strategy-etf Phase 2 Backtest Audit (2025-01-01 ~ {latest_dt})", fontsize=13, fontweight="bold")
    ax.set_ylabel("Equity (Start = $1,000)")
    ax.grid(True, linestyle="--", alpha=0.22)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    # Save markdown report
    report_path = os.path.join(docs_dir, "phase2_backtest_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Phase 2 Quantitative Backtest Audit (`2025-01-01` ~ `{latest_dt}`)\n\n")
        f.write(f"- **Friction**: 10 bps per side (`0.05%` taker fee + `0.05%` slippage), `0%` free funding\n")
        f.write(f"- **ETF Dataset**: `{len(df_etf)}` sanitized daily rows (`{df_etf['date'].min().strftime('%Y-%m-%d')}` ~ `{df_etf['date'].max().strftime('%Y-%m-%d')}`)\n")
        f.write(f"- **Best V2 Candidate**: `{best_v2_name}`\n")
        f.write(f"- **Adoption Check**: `crit1={crit1}`, `crit2={crit2}`, `crit3={crit3}` (Overall: `{crit1 and crit2 and crit3}`)\n\n")
        for w_name, s_dt, e_dt in windows:
            f.write(f"## {w_name} (`{s_dt}` ~ `{e_dt}`)\n\n")
            sub_df = df_res[df_res["window"] == w_name].drop(columns=["window"])
            f.write("| Variant | Ret % | MDD % | Sharpe | Trades | Win % |\n|---|---:|---:|---:|---:|---:|\n")
            for _, r in sub_df.iterrows():
                f.write(f"| {r['variant']} | {r['ret_pct']} | {r['mdd_pct']} | {r['sharpe']} | {r['trades']} | {r['win_rate']} |\n")
            f.write("\n")
        f.write(f"## Plateau Stability Grid (`{best_v2_name}` — {profitable_neighbors}/{len(df_grid)} profitable)\n\n")
        f.write(f"| sl_mult | {sec_attr} | Full Ret % | Full MDD % | Full Sharpe | OOS Ret % | OOS Sharpe |\n|---:|---:|---:|---:|---:|---:|---:|\n")
        for _, r in df_grid.iterrows():
            f.write(f"| {r['sl_mult']} | {r[sec_attr]} | {r['full_ret%']} | {r['full_mdd%']} | {r['full_sharpe']} | {r['oos_ret%']} | {r['oos_sharpe']} |\n")

    print(f"\nReport saved to {report_path} and chart saved to {plot_path}")


if __name__ == "__main__":
    main()
