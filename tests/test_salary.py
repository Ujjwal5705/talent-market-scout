import pytest

from scout.salary import guess_period, parse_pay_text, pay_for_posting, summarise, to_annual
from scout.schemas import AnnualPay, Posting


def posting(**kwargs) -> Posting:
    return Posting(**{"id": "1", "title": "Data Analyst", "currency": "USD", **kwargs})


@pytest.mark.parametrize(
    ("value", "currency", "expected"),
    [
        (85_000, "USD", "year"),
        (45, "USD", "hour"),
        (450, "USD", "day"),
        (6_500, "USD", "month"),
        (900_000, "INR", "year"),
        (40_000, "INR", "month"),
        (3, "USD", None),
    ],
)
def test_guess_period(value, currency, expected):
    assert guess_period(value, currency) == expected


@pytest.mark.parametrize(
    ("text", "currency", "expected"),
    [
        ("$45 per hour", "USD", (93_600, 93_600, "hour")),
        ("$40-$50/hr", "USD", (83_200, 104_000, "hour")),
        ("8-12 LPA", "INR", (800_000, 1_200_000, "year")),
        ("Rs 25,000 - 35,000 per month", "INR", (300_000, 420_000, "month")),
        ("$60k to $75k", "USD", (60_000, 75_000, "year")),
        ("6 to 9 lakhs per annum", "INR", (600_000, 900_000, "year")),
        ("£30,000 pa", "GBP", (30_000, 30_000, "year")),
        ("£350 a day", "GBP", (91_000, 91_000, "day")),
    ],
)
def test_parse_pay_text(text, currency, expected):
    assert parse_pay_text(text, currency) == pytest.approx(expected[:2] + (expected[2],))


@pytest.mark.parametrize("text", ["competitive", "best in industry", "", "$1 to $900,000"])
def test_unreadable_pay_is_dropped(text):
    assert parse_pay_text(text, "USD") is None


def test_to_annual_handles_swapped_and_single_values():
    assert to_annual(90_000, 70_000, "USD") == (70_000, 90_000, "year")
    assert to_annual(None, 80_000, "USD") == (80_000, 80_000, "year")
    assert to_annual(0, 0, "USD") is None


def test_predicted_salary_is_not_disclosed_pay():
    assert pay_for_posting(posting(salary_min=70_000, salary_is_predicted=True)) is None


def test_text_is_used_when_the_api_has_no_salary():
    pay = pay_for_posting(posting(), "$50/hour")
    assert pay.source == "text"
    assert pay.midpoint == 104_000


def test_currency_rate_is_applied():
    pay = pay_for_posting(posting(currency="INR", salary_min=1_000_000), rate=0.01)
    assert pay.midpoint == 10_000


def test_summarise():
    pay = [
        AnnualPay(posting_id=str(v), low=v, high=v, source="api", original_period="year")
        for v in (10, 20, 30, 40, 50)
    ]
    assert summarise(pay) == (20, 30, 40)
    assert summarise([]) is None
