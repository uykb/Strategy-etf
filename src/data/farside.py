"""Farside US Bitcoin ETF flow scraper, HTML parser, cache sanitizer, and freshness guard."""

import json
import os
import re
from typing import Optional, Tuple

from bs4 import BeautifulSoup
import pandas as pd
import requests


FARSIDE_URLS = [
    "https://farside.co.uk/bitcoin-etf-flow-all-data/",
    "https://farside.co.uk/btc/",
    "https://farside.co.uk/us-btc-etf-flow-data/",
]

KNOWN_ETF_TICKERS = {"IBIT", "FBTC", "BITB", "ARKB", "GBTC", "BTCO", "EZBC", "BRRR", "HODL", "BTCW"}
DATE_PATTERN = re.compile(r"^\d{1,2}\s+[A-Za-z]{3}\s+\d{4}$")

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Sec-Ch-Ua": '"Not_A Brand";v="8", "Chromium";v="120", "Google Chrome";v="120"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}


def _parse_flow_cell(raw_text: str) -> Optional[float]:
    """Parse Farside numeric cell; returns None if empty/placeholder or unparseable."""
    text = raw_text.replace("$", "").replace(",", "").strip()
    if text in {"", "-", "--", "NaN", "N/A", "na", "null"}:
        return None
    if text.startswith("(") and text.endswith(")"):
        inner = text[1:-1].strip()
        if inner in {"", "-", "0", "0.0"}:
            return 0.0
        try:
            return -float(inner)
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def _find_total_col_index(table) -> Optional[int]:
    """Verify table is a BTC ETF daily flow table and return the exact 'Total' column index."""
    rows = table.find_all("tr")
    header_rows = rows[:4]
    header_tokens_all = set()
    total_idx = None

    for tr in header_rows:
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if not cells:
            continue
        for c in cells:
            for tok in re.split(r"[\s/]+", c.upper()):
                if tok:
                    header_tokens_all.add(tok)
        for idx, c in enumerate(cells):
            norm = c.strip().lower()
            if norm == "total" or norm == "total net" or norm.startswith("total"):
                total_idx = idx

    matched_tickers = header_tokens_all.intersection(KNOWN_ETF_TICKERS)
    if total_idx is not None and len(matched_tickers) >= 2:
        return total_idx
    return None


def parse_farside_html(html: str, max_abs_daily_m: float = 5000.0) -> pd.DataFrame:
    """
    Parse Farside HTML into a clean DataFrame ['date', 'etf_flow'].
    - Only parses tables containing >=2 known ETF tickers and an explicit 'Total' column.
    - Never falls back to cols[-2] when Total is missing/pending.
    - Rejects outliers exceeding max_abs_daily_m (prevents cumulative totals leaking in).
    """
    if not html:
        return pd.DataFrame(columns=["date", "etf_flow"])

    soup = BeautifulSoup(html, "html.parser")
    parsed = []

    for table in soup.find_all("table"):
        total_idx = _find_total_col_index(table)
        if total_idx is None:
            continue

        for tr in table.find_all("tr"):
            cols = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
            if len(cols) <= total_idx:
                continue
            date_str = cols[0].strip()
            if not DATE_PATTERN.match(date_str):
                continue

            val = _parse_flow_cell(cols[total_idx])
            if val is None:
                # Incomplete / unpublished row ('-' or blank); skip instead of guessing
                continue
            if abs(val) > max_abs_daily_m:
                print(f"Warning: Skipping outlier ETF flow {val} on {date_str} (exceeds ±{max_abs_daily_m}M)")
                continue
            parsed.append({"date_str": date_str, "etf_flow": float(val)})

        if parsed:
            break

    if not parsed:
        return pd.DataFrame(columns=["date", "etf_flow"])

    df = pd.DataFrame(parsed)
    df["date"] = pd.to_datetime(df["date_str"], format="%d %b %Y", errors="coerce")
    return sanitize_etf_df(df, max_abs_daily_m=max_abs_daily_m)


def sanitize_etf_df(df: pd.DataFrame, max_abs_daily_m: float = 5000.0) -> pd.DataFrame:
    """Normalize, filter outliers, deduplicate, and sort an ETF flow DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "etf_flow"])
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["etf_flow"] = pd.to_numeric(out["etf_flow"], errors="coerce")
    out = out.dropna(subset=["date", "etf_flow"])
    out = out[out["etf_flow"].abs() <= max_abs_daily_m]
    out = out[["date", "etf_flow"]].drop_duplicates(subset=["date"], keep="last")
    return out.sort_values("date").reset_index(drop=True)


def _load_cache(cache_path: str, max_abs_daily_m: float) -> pd.DataFrame:
    if not os.path.exists(cache_path):
        return pd.DataFrame(columns=["date", "etf_flow"])
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return sanitize_etf_df(pd.DataFrame(raw), max_abs_daily_m=max_abs_daily_m)
    except Exception as exc:
        print(f"Error loading ETF cache ({cache_path}): {exc}")
        return pd.DataFrame(columns=["date", "etf_flow"])


def _save_cache(df: pd.DataFrame, cache_path: str) -> None:
    try:
        records = df.to_dict(orient="records")
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(records, f, default=str, indent=2)
    except Exception as exc:
        print(f"Failed to write ETF cache ({cache_path}): {exc}")


def fetch_farside_etf_data(
    cache_path: str = "etf_cache.json",
    farside_proxy: Optional[str] = None,
    max_abs_daily_m: float = 5000.0,
    timeout: int = 15,
    write_cache: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """
    Fetch ETF flow data from Farside (direct first, then optional FARSIDE_PROXY),
    merge with existing sanitized cache so short fallback tables never erase history,
    and fall back to local cache on total failure.
    """
    cached_df = _load_cache(cache_path, max_abs_daily_m=max_abs_daily_m)
    fresh_df = pd.DataFrame(columns=["date", "etf_flow"])
    source_used = "cache"

    # Build ordered transport attempts: direct first, then proxy (only if configured)
    proxy_candidates = [None]
    if farside_proxy:
        proxy_candidates.append(farside_proxy)

    # 1. Try curl_cffi (Chrome TLS impersonation)
    try:
        from curl_cffi import requests as c_requests

        for proxy_url in proxy_candidates:
            proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else {"http": "", "https": ""}
            mode_label = "proxy" if proxy_url else "direct"
            for url in FARSIDE_URLS:
                try:
                    res = c_requests.get(
                        url,
                        headers=BROWSER_HEADERS,
                        impersonate="chrome120",
                        timeout=timeout,
                        proxies=proxies,
                    )
                    if res.status_code == 200:
                        candidate = parse_farside_html(res.text, max_abs_daily_m=max_abs_daily_m)
                        if not candidate.empty:
                            fresh_df = candidate
                            source_used = f"curl_cffi ({mode_label}): {url}"
                            print(f"Fetched {len(fresh_df)} ETF rows via {source_used}")
                            break
                except Exception as exc:
                    print(f"curl_cffi ({mode_label}) {url} failed: {exc}")
            if not fresh_df.empty:
                break
    except ImportError:
        print("curl_cffi not installed; using standard requests.")

    # 2. Fallback to standard requests
    if fresh_df.empty:
        for proxy_url in proxy_candidates:
            session = requests.Session()
            session.trust_env = False
            proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
            mode_label = "proxy" if proxy_url else "direct"
            for url in FARSIDE_URLS:
                try:
                    res = session.get(url, headers=BROWSER_HEADERS, timeout=timeout, proxies=proxies)
                    if res.status_code == 200:
                        candidate = parse_farside_html(res.text, max_abs_daily_m=max_abs_daily_m)
                        if not candidate.empty:
                            fresh_df = candidate
                            source_used = f"requests ({mode_label}): {url}"
                            print(f"Fetched {len(fresh_df)} ETF rows via {source_used}")
                            break
                except Exception as exc:
                    print(f"requests ({mode_label}) {url} failed: {exc}")
            if not fresh_df.empty:
                break

    if not fresh_df.empty:
        merged = sanitize_etf_df(
            pd.concat([cached_df, fresh_df], ignore_index=True),
            max_abs_daily_m=max_abs_daily_m,
        )
        if write_cache:
            _save_cache(merged, cache_path)
        return merged, {"source": source_used, "used_cache": False, "fresh_rows": len(fresh_df)}

    print("Warning: Live Farside fetch failed. Using sanitized local ETF cache.")
    return cached_df, {"source": "cache", "used_cache": True, "fresh_rows": 0}


def check_etf_freshness(
    df_etf: pd.DataFrame,
    ref_date: pd.Timestamp,
    max_stale_days: int = 4,
) -> dict:
    """Check whether latest ETF flow date is unacceptably stale relative to ref_date."""
    if df_etf is None or df_etf.empty:
        return {"latest_date": None, "calendar_lag_days": None, "is_stale": True}

    latest_dt = pd.to_datetime(df_etf["date"].max()).normalize()
    ref_norm = pd.to_datetime(ref_date).normalize()
    lag_days = int((ref_norm - latest_dt).days)
    return {
        "latest_date": latest_dt,
        "calendar_lag_days": lag_days,
        "is_stale": lag_days > max_stale_days,
    }
