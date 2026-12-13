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


def test_dedupe_by_id_and_by_content():
    jobs = [job("1"), job("1"), job("2", title="data analyst"), job("3", company="Other")]
    assert [p.id for p in dedupe(jobs)] == ["1", "3"]


def test_missing_company_compares_description():
    jobs = [
        job("1", company=None, description="SQL role"),
        job("2", company=None, description="SQL role"),
        job("3", company=None, description="Excel role"),
    ]
    assert [p.id for p in dedupe(jobs)] == ["1", "3"]
