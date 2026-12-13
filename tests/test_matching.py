import pytest

from scout.matching import dedupe, title_matches
from scout.schemas import Posting


def job(id, title="Data Analyst", company="Acme", location="Bangalore", **kwargs):
    return Posting(id=id, title=title, company=company, location=location, currency="INR", **kwargs)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Senior Data Analyst - Payments", True),
        ("Data Analysts (Remote)", True),
        ("Analyst, Data & Insights", True),
        ("Data Engineer", False),
        ("Business Analyst", False),
    ],
)
def test_title_matches(title, expected):
    assert title_matches(title, ["Data Analyst"]) is expected


def test_any_variant_is_enough():
    assert title_matches("BI Analyst", ["Data Analyst", "BI Analyst"])


def ids(*jobs):
    return [p.id for p in dedupe(list(jobs))]


def test_dedupe_by_id():
    assert ids(job("1"), job("1"), job("2", company="Other")) == ["1", "2"]


def test_same_ad_under_another_employer_name_is_a_duplicate():
    text = "Imagine next. We build bridges."
    assert ids(
        job("1", company="Parsons", location="Houston, Harris County", description=text),
        job("2", company="Parsons Corporation", location="Midtown, Houston", description=text),
    ) == ["1"]


def test_same_ad_in_two_cities_is_kept():
    text = "Join our cloud team."
    assert ids(
        job("1", location="Dallas, Dallas County", description=text),
        job("2", location="Austin, Travis County", description=text),
    ) == ["1", "2"]


def test_same_title_with_other_text_is_kept():
    assert ids(job("1", description="SQL role"), job("2", description="Excel role")) == ["1", "2"]


def test_ads_without_text_fall_back_to_the_employer():
    assert ids(job("1"), job("2", title="data analyst"), job("3", company="Other")) == ["1", "3"]
