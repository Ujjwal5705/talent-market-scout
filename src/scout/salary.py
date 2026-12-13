"""Turn messy pay data into yearly figures in one currency.

Adzuna gives salary numbers with no period, and the ad text can say anything from
"$45/hr" to "8-12 LPA". Anything we cannot read with confidence is dropped. A smaller
clean sample is more useful than a large one with bad values in it.
"""

import re
from statistics import median, quantiles

from scout.schemas import AnnualPay, Posting

PERIODS_PER_YEAR = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080}

# Believable yearly pay for a full time job, used to catch values in the wrong period
YEARLY_RANGE = {
    "USD": (15_000, 1_000_000),
    "GBP": (12_000, 600_000),
    "EUR": (10_000, 600_000),
    "CHF": (25_000, 700_000),
    "CAD": (20_000, 800_000),
    "AUD": (25_000, 800_000),
    "NZD": (25_000, 600_000),
    "SGD": (15_000, 800_000),
    "INR": (100_000, 30_000_000),
    "PLN": (35_000, 1_500_000),
    "BRL": (15_000, 1_500_000),
    "MXN": (60_000, 5_000_000),
    "ZAR": (40_000, 5_000_000),
}

# Pay is mostly quoted per month in these markets, so try that before hourly
MONTHLY_FIRST = {"INR", "SGD", "PLN", "BRL", "MXN", "ZAR"}

# A range wider than this usually means a placeholder such as 0 to 100000
MAX_SPREAD = 4

PERIOD_PATTERNS = [
    ("year", r"\b(per|a|an|/)\s*(year|annum)\b|\bannual(ly)?\b|\byearly\b|\bp\.?\s?a\b|\blpa\b"),
    ("month", r"\b(per|a)\s*month\b|/\s*(month|mo)\b|\bmonthly\b|\bp\.?\s?m\b|\bpcm\b"),
    ("week", r"\b(per|a)\s*week\b|/\s*(week|wk)\b|\bweekly\b|\bp\.?\s?w\b"),
    ("day", r"\b(per|a)\s*day\b|/\s*day\b|\bdaily\b|\bp\.?\s?d\b"),
    ("hour", r"\b(per|an)\s*hour\b|/\s*(hour|hr|h)\b|\bhourly\b|\bp\.?\s?h\b"),
]

NUMBER = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(k\b|lakhs?\b|lacs?\b|lpa\b|l\b|crores?\b|cr\b)?", re.I
)
UNITS = {"k": 1_000, "la": 100_000, "lp": 100_000, "l": 100_000, "cr": 10_000_000}


def period_from_text(text: str) -> str | None:
    """Find the pay period in a short pay phrase such as '$45 per hour'."""
    for period, pattern in PERIOD_PATTERNS:
        if re.search(pattern, text, re.I):
            return period
    return None


def guess_period(value: float, currency: str) -> str | None:
    """Pick the period that makes a bare number a believable yearly salary."""
    low, high = YEARLY_RANGE.get(currency, (10_000, 1_000_000))
    if low <= value <= high:
        return "year"
    order = ["month", "day", "hour"] if currency in MONTHLY_FIRST else ["hour", "day", "month"]
    # Be stricter when guessing than when the number already looks yearly
    for period in order:
        if low <= value * PERIODS_PER_YEAR[period] <= high * 0.4:
            return period
    return None


def to_annual(
    low: float | None, high: float | None, currency: str, period: str | None = None
) -> tuple[float, float, str] | None:
    """Return (low, high, original period) per year, or None when the data is not usable."""
    values = sorted(v for v in (low, high) if v and v > 0)
    if not values:
        return None
    low, high = values[0], values[-1]
    if high / low > MAX_SPREAD:
        return None
    period = period or guess_period((low + high) / 2, currency)
    if period is None:
        return None
    factor = PERIODS_PER_YEAR[period]
    floor, ceiling = YEARLY_RANGE.get(currency, (10_000, 1_000_000))
    if low * factor < floor or high * factor > ceiling:
        return None
    return low * factor, high * factor, period


def parse_pay_text(text: str, currency: str) -> tuple[float, float, str] | None:
    """Read a pay phrase copied from a job ad, for example '8-12 LPA' or '$60k to $75k'."""
    found = NUMBER.findall(text)[:2]
    if not found:
        return None
    units = [unit.lower() for _, unit in found]
    # In '8-12 LPA' only the last number carries the unit, so share it
    shared = next((u for u in reversed(units) if u), "")
    values = []
    for (number, _), unit in zip(found, units, strict=True):
        value = float(number.replace(",", ""))
        unit = unit or (shared if value < 1_000 else "")
        key = unit[:2] if unit[:2] in UNITS else unit[:1]
        values.append(value * UNITS.get(key, 1))
    return to_annual(min(values), max(values), currency, period_from_text(text))


def pay_for_posting(
    posting: Posting, pay_text: str | None = None, rate: float = 1.0
) -> AnnualPay | None:
    """Best available disclosed pay for one posting.

    Salaries that Adzuna estimated itself are ignored because the employer never said them.
    """
    result, source = None, "api"
    if not posting.salary_is_predicted:
        hint = period_from_text(pay_text) if pay_text else None
        result = to_annual(posting.salary_min, posting.salary_max, posting.currency, hint)
        if result is None and hint:
            result = to_annual(posting.salary_min, posting.salary_max, posting.currency)
    if result is None and pay_text:
        result, source = parse_pay_text(pay_text, posting.currency), "text"
    if result is None:
        return None
    low, high, period = result
    return AnnualPay(
        posting_id=posting.id,
        low=low * rate,
        high=high * rate,
        source=source,
        original_period=period,
    )


def summarise(pay: list[AnnualPay]) -> tuple[float, float, float] | None:
    """Return the 25th percentile, median and 75th percentile of the midpoints."""
    points = [p.midpoint for p in pay]
    if not points:
        return None
    if len(points) == 1:
        return points[0], points[0], points[0]
    q1, _, q3 = quantiles(points, n=4, method="inclusive")
    return q1, median(points), q3
