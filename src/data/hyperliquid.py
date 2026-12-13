"""Hyperliquid L1 API client for real wallet positions and BTC market context (Funding/OI)."""

from typing import Optional
import requests


HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"


def _direct_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # Never route Hyperliquid through Farside proxy
    return session


def fetch_hyperliquid_position(wallet_address: str, timeout: int = 10) -> Optional[dict]:
    """
    Query Hyperliquid clearinghouseState for BTC perp position and account value.
    Returns None on API/network failure so caller can distinguish error from FLAT.
    """
    if not wallet_address:
        return None

    payload = {"type": "clearinghouseState", "user": wallet_address}
    headers = {"Content-Type": "application/json"}

    try:
        res = _direct_session().post(HYPERLIQUID_INFO_URL, json=payload, headers=headers, timeout=timeout)
        if res.status_code != 200:
            print(f"Hyperliquid API Error: {res.status_code}, {res.text}")
            return None

        data = res.json()
        margin_summary = data.get("marginSummary", {}) or {}
        account_value = float(margin_summary.get("accountValue", 0.0) or 0.0)
        total_margin_used = float(margin_summary.get("totalMarginUsed", 0.0) or 0.0)

        for ap in data.get("assetPositions", []):
            pos = ap.get("position", {})
            if pos.get("coin") == "BTC":
                szi = float(pos.get("szi", 0.0) or 0.0)
                entry_px = float(pos.get("entryPx", 0.0) or 0.0)
                unrealized_pnl = float(pos.get("unrealizedPnl", 0.0) or 0.0)
                margin_used = float(pos.get("marginUsed", total_margin_used) or 0.0)
                return {
                    "has_position": szi != 0.0,
                    "szi": szi,
                    "side": "LONG" if szi > 0 else ("SHORT" if szi < 0 else "FLAT"),
                    "entry_price": entry_px,
                    "unrealized_pnl": unrealized_pnl,
                    "margin_used": margin_used,
                    "account_value": account_value,
                }

        return {
            "has_position": False,
            "side": "FLAT",
            "szi": 0.0,
            "entry_price": 0.0,
            "unrealized_pnl": 0.0,
            "margin_used": total_margin_used,
            "account_value": account_value,
        }
    except Exception as exc:
        print(f"Exception fetching Hyperliquid position: {exc}")
        return None


def fetch_hyperliquid_market_ctx(coin: str = "BTC", timeout: int = 10) -> Optional[dict]:
    """
    Fetch free real-time Funding Rate, Open Interest, and Mark/Oracle prices
    from Hyperliquid metaAndAssetCtxs.
    Note: Hyperliquid 'funding' field is the 1-hour funding rate.
    """
    payload = {"type": "metaAndAssetCtxs"}
    headers = {"Content-Type": "application/json"}

    try:
        res = _direct_session().post(HYPERLIQUID_INFO_URL, json=payload, headers=headers, timeout=timeout)
        if res.status_code != 200:
            print(f"Hyperliquid market ctx error: {res.status_code}")
            return None

        data = res.json()
        if not isinstance(data, list) or len(data) < 2:
            return None

        universe = data[0].get("universe", [])
        ctxs = data[1]
        for idx, asset in enumerate(universe):
            if asset.get("name") == coin and idx < len(ctxs):
                ctx = ctxs[idx]
                funding_1h = float(ctx.get("funding", 0.0) or 0.0)
                oi_btc = float(ctx.get("openInterest", 0.0) or 0.0)
                mark_px = float(ctx.get("markPx", 0.0) or 0.0)
                oracle_px = float(ctx.get("oraclePx", 0.0) or 0.0)
                premium = float(ctx.get("premium", 0.0) or 0.0)
                return {
                    "coin": coin,
                    "funding_1h": funding_1h,
                    "funding_8h_pct": funding_1h * 8.0 * 100.0,
                    "funding_ann_pct": funding_1h * 24.0 * 365.0 * 100.0,
                    "oi_btc": oi_btc,
                    "mark_px": mark_px,
                    "oracle_px": oracle_px,
                    "oi_usd_b": (oi_btc * mark_px) / 1e9,
                    "premium_pct": premium * 100.0,
                }
        return None
    except Exception as exc:
        print(f"Exception fetching Hyperliquid market ctx: {exc}")
        return None
