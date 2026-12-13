"""Signal & equity ledger persistence and weekly Telegram summary chart generator."""

import os
from typing import Optional

import pandas as pd


LEDGER_COLUMNS = [
    "date",
    "etf_date",
    "etf_flow",
    "sopr_28ma",
    "btc_open",
    "btc_close",
    "atr_14",
    "vol_20",
    "signal",
    "pos_state",
    "entry_price",
    "locked_sl",
    "locked_tp",
    "hl_szi",
    "hl_unrealized_pnl",
    "hl_account_value",
    "funding_ann_pct",
    "oi_usd_b",
    "fng_value",
    "ahr999",
    "action_note",
]


def append_ledger_row(row_dict: dict, path: str = "data/ledger.csv") -> pd.DataFrame:
    """Upsert a daily record by 'date' into ledger.csv and return sorted DataFrame."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    normalized = {col: row_dict.get(col, "") for col in LEDGER_COLUMNS}
    new_df = pd.DataFrame([normalized])

    if os.path.exists(path):
        try:
            existing = pd.read_csv(path, dtype={"date": str, "etf_date": str})
            for col in LEDGER_COLUMNS:
                if col not in existing.columns:
                    existing[col] = ""
            existing = existing[existing["date"].astype(str) != str(normalized["date"])]
            combined = pd.concat([existing[LEDGER_COLUMNS], new_df], ignore_index=True)
        except Exception as exc:
            print(f"Warning: recreating corrupted ledger ({exc})")
            combined = new_df
    else:
        combined = new_df

    combined = combined.sort_values("date").reset_index(drop=True)
    combined.to_csv(path, index=False, encoding="utf-8")
    return combined


def generate_weekly_chart(
    df_btc: pd.DataFrame,
    df_etf: pd.DataFrame,
    ledger_path: str = "data/ledger.csv",
    out_path: str = "data/weekly_report.png",
    lookback_days: int = 45,
) -> Optional[str]:
    """Render a crisp headless dark-theme 2-panel BTC + ETF Flow chart (English labels for CI safety)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    if df_btc is None or df_btc.empty:
        return None

    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    df_plot = df_btc.copy().sort_values("date").reset_index(drop=True)
    df_plot["ema20"] = df_plot["close"].ewm(span=20, adjust=False).mean()
    df_plot["ema50"] = df_plot["close"].ewm(span=50, adjust=False).mean()
    df_plot = df_plot.tail(lookback_days).copy()

    df_m = pd.merge(df_plot, df_etf[["date", "etf_flow"]], on="date", how="left")
    df_m["etf_flow"] = df_m["etf_flow"].fillna(0.0)

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("#0f1419")
    for ax in (ax1, ax2):
        ax.set_facecolor("#151c24")
        ax.grid(True, linestyle="--", alpha=0.22, color="#7a8b99")

    # Panel 1: BTC price + EMA20/50 + ledger signal markers
    ax1.plot(df_m["date"], df_m["close"], color="#f7931a", linewidth=2.0, label="BTC Close")
    ax1.plot(df_m["date"], df_m["ema20"], color="#4fc3f7", linewidth=1.2, alpha=0.9, label="EMA 20")
    ax1.plot(df_m["date"], df_m["ema50"], color="#ba68c8", linewidth=1.2, alpha=0.9, label="EMA 50")

    if os.path.exists(ledger_path):
        try:
            ldf = pd.read_csv(ledger_path)
            if not ldf.empty and "date" in ldf.columns and "signal" in ldf.columns:
                ldf["date"] = pd.to_datetime(ldf["date"], errors="coerce")
                ldf = ldf[ldf["date"].isin(df_m["date"])]
                longs = ldf[ldf["signal"].astype(str).str.contains("LONG", na=False)]
                shorts = ldf[ldf["signal"].astype(str).str.contains("SHORT", na=False)]
                if not longs.empty:
                    ax1.scatter(longs["date"], longs["btc_close"].astype(float), marker="^", s=70, color="#00e676", zorder=5, label="LONG Signal")
                if not shorts.empty:
                    ax1.scatter(shorts["date"], shorts["btc_close"].astype(float), marker="v", s=70, color="#ff5252", zorder=5, label="SHORT Signal")
        except Exception as exc:
            print(f"Warning: could not overlay ledger markers: {exc}")

    last_dt = df_m["date"].iloc[-1].strftime("%Y-%m-%d")
    last_px = df_m["close"].iloc[-1]
    ax1.set_title(f"BTC Strategy Monitor ({lookback_days}D) | Latest {last_dt}: ${last_px:,.0f}", fontsize=13, fontweight="bold", pad=10)
    ax1.set_ylabel("BTC Price (USD)", fontsize=10)
    ax1.legend(loc="upper left", frameon=False, fontsize=9)

    # Panel 2: ETF daily flows
    colors = ["#00c853" if v >= 0 else "#ff5252" for v in df_m["etf_flow"]]
    ax2.bar(df_m["date"], df_m["etf_flow"], color=colors, alpha=0.85, width=0.75)
    ax2.axhline(0.0, color="#9aa7b2", linewidth=0.9)
    ax2.set_ylabel("ETF Flow ($M)", fontsize=10)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate()

    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
