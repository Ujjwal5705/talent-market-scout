from datetime import UTC, datetime, timedelta

import pytest
from fakes import PLAN, make_postings

from scout.schemas import SkillCount
from scout.stats import build_stats, confidence, outlook

NOW = datetime(2026, 12, 13, tzinfo=UTC)


def stats(postings, **kwargs):
    options = {
        "postings": postings,
        "analysed": [],
        "skills": [],
        "plan": PLAN,
        "live_ads": len(postings),
        "widened": False,
        "currency": "INR",
        "rate": 1.0,
        "now": NOW,
    }
    return build_stats(**{**options, **kwargs})


def fact(result, id):
    return next(f for f in result.facts if f.id == id)


@pytest.mark.parametrize(
    ("sample", "weak", "expected"),
    [
        (40, {}, "High"),
        (39, {}, "Medium"),
        (10, {}, "Medium"),
        (9, {}, "Low"),
        (60, {"widened": True}, "Medium"),
        (60, {"widened": True, "mixed": True}, "Low"),
        (0, {"widened": True, "mixed": True}, "Low"),
    ],
)
def test_confidence(sample, weak, expected):
    assert confidence(sample, **weak)[0] == expected


@pytest.mark.parametrize(
    ("employers", "live", "old", "widened", "found", "expected"),
    [
        (18, 56, 0.10, False, 50, "Favourable"),
        (55, 63, 0.31, False, 62, "Competitive"),
        (30, 441, 0.34, False, 98, "Competitive"),
        (48, 70, 0.36, False, 67, "Hard to fill"),
        (5, 20, 0.10, True, 20, "Competitive"),
        (2, 2, 0.00, True, 2, "Hard to fill"),
    ],
)
def test_outlook(employers, live, old, widened, found, expected):
    label, signals = outlook(employers, live, old, widened, found)
    assert label == expected
    assert signals


def test_pay_band_uses_only_stated_pay():
    stated = make_postings(12, salary_min=1_000_000, salary_max=1_200_000)
    estimated = make_postings(8, start=12, salary_min=9_000_000, salary_is_predicted=True)
    result = stats(stated + estimated)
    assert result.salary_band.median == 1_100_000
    assert result.salary_band.postings_count == 12
    assert fact(result, "disclosure").text == "12 of 20 ads (60%) state their pay."
    assert fact(result, "pay").confidence == "Medium"


def test_no_band_from_one_or_two_ads():
    result = stats(make_postings(2, salary_min=1_000_000) + make_postings(30, start=2))
    assert result.salary_band is None
    assert "too few" in result.salary_note
    assert not any(f.id == "pay" for f in result.facts)


def test_wide_pay_lowers_confidence():
    low = make_postings(25, salary_min=400_000)
    high = make_postings(25, start=25, salary_min=2_000_000)
    assert fact(stats(low + high), "pay").confidence == "Medium"


def test_old_ads_outside_thirty_days_do_not_count_as_slow():
    ancient = make_postings(20, created=NOW - timedelta(days=50))
    fresh = make_postings(10, start=20, created=NOW - timedelta(days=2))
    assert stats(ancient + fresh).outlook == "Favourable"


def test_skill_fact_is_measured_on_all_live_ads():
    skill = SkillCount(
        name="SQL", count=300, out_of=400, posting_ids=["1", "2"], source="full text"
    )
    result = fact(stats(make_postings(50), skills=[skill]), "skill_3")
    assert result.text == "SQL is mentioned in 300 of 400 live ads (75%)."
    assert result.postings_count == 400
    assert result.confidence == "High"


def test_no_postings_gives_low_confidence_and_no_crash():
    result = stats([], widened=True)
    assert result.outlook == "Hard to fill"
    assert result.salary_band is None
    assert {f.confidence for f in result.facts} == {"Low"}
