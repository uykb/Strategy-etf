"""Alternative.me Fear & Greed Index fetcher (direct, no proxy)."""

from typing import Optional
import requests


LABEL_CN_MAP = {
    "Extreme Fear": "极度恐惧",
    "Fear": "恐惧",
    "Neutral": "中性",
    "Greed": "贪婪",
    "Extreme Greed": "极度贪婪",
}


def fetch_fear_greed_index(timeout: int = 10) -> Optional[dict]:
    """Fetch latest BTC Fear & Greed Index (0=Extreme Fear, 100=Extreme Greed)."""
    session = requests.Session()
    session.trust_env = False
    try:
        res = session.get("https://api.alternative.me/fng/?limit=1", timeout=timeout)
        if res.status_code != 200:
            return None
        data = res.json().get("data", [{}])[0]
        value = int(data.get("value", -1))
        if value < 0:
            return None
        label = data.get("value_classification", "N/A")
        label_cn = LABEL_CN_MAP.get(label, label)
        if value <= 25:
            emoji = "😱"
        elif value <= 45:
            emoji = "😨"
        elif value <= 55:
            emoji = "😐"
        elif value <= 75:
            emoji = "😏"
        else:
            emoji = "🤑"
        return {"value": value, "label": label_cn, "label_en": label, "emoji": emoji}
    except Exception as exc:
        print(f"Failed to fetch Fear & Greed Index: {exc}")
        return None
