"""Currency rates from the free Frankfurter API, which uses European Central Bank data."""

import httpx

URL = "https://api.frankfurter.dev/v1/latest"


def get_rate(source: str, target: str) -> tuple[float, str] | None:
    """Return (rate, date), or None when the rate is not available."""
    if source == target:
        return 1.0, ""
    try:
        response = httpx.get(URL, params={"base": source, "symbols": target}, timeout=10)
        response.raise_for_status()
        data = response.json()
        return float(data["rates"][target]), data["date"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None
