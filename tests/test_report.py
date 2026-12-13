"""The brief must never contain a number or a skill that is not backed by postings."""

import pytest
from fakes import FakeJobs, FakeLLM, make_postings, write
from test_graph import plenty, start

from scout.llm import LLMError
from scout.schemas import BatchExtraction, BriefDraft
from scout.text import tidy, unsupported_numbers


def brief_from(llm, jobs=None, **context):
    _, _, result = start(llm, jobs or FakeJobs(plenty), **context)
    return result["brief"]


def test_brief_covers_every_section():
    brief = brief_from(FakeLLM())
    assert {i.dimension for i in brief.insights} == {"demand", "compensation", "skills"}
    assert all(i.confidence and i.confidence_reason for i in brief.insights)
    assert brief.original_request == "anything"
    assert brief.run_notes.postings_analysed == 120
    assert brief.recommendations.lead_skills == ["SQL"]  # the made up skill is gone


def test_every_insight_points_at_known_ads():
    brief = brief_from(FakeLLM())
    known = {s.id for s in brief.sources}
    for insight in brief.insights:
        assert set(insight.posting_ids) <= known


def test_invented_number_is_sent_back_once():
    drafts = []

    def lie_then_fix(user):
        draft = write(user)
        if not drafts:
            draft.insights[0].finding = "There are 999 ads."
        drafts.append(user)
        return draft

    brief = brief_from(FakeLLM(replies={BriefDraft: lie_then_fix}))
    assert len(drafts) == 2
    assert "999" in drafts[1]
    assert "999" not in brief.model_dump_json()


def test_stubborn_invented_numbers_are_replaced():
    def always_lie(user):
        draft = write(user)
        draft.summary = "Demand grew 250% this year."
        draft.insights[0].finding = "There are 999 ads."
        return draft

    brief = brief_from(FakeLLM(replies={BriefDraft: always_lie}))
    assert "250" not in brief.summary
    assert brief.insights[0].finding.startswith("120 relevant and unique ads")


def test_brief_is_still_written_when_the_model_is_down():
    brief = brief_from(FakeLLM(replies={BriefDraft: LLMError("allowance used up")}))
    assert "120 relevant and unique ads" in brief.summary
    assert brief.hiring_outlook.label == "Competitive"
    assert "allowance used up" in brief.run_notes.warnings[0]


def test_one_failed_batch_does_not_stop_the_run():
    calls = []

    def fail_first(user):
        calls.append(user)
        return LLMError("busy") if len(calls) == 1 else FakeLLM().replies[BatchExtraction](user)

    brief = brief_from(FakeLLM(replies={BatchExtraction: fail_first}))
    assert brief.run_notes.postings_analysed == 105
    assert "15 postings could not be analysed" in brief.run_notes.warnings[0]


def test_ads_the_model_skipped_are_asked_for_again():
    def skip_some(user):
        full = FakeLLM().replies[BatchExtraction](user)
        full.items = full.items[:10]
        return full

    brief = brief_from(FakeLLM(replies={BatchExtraction: skip_some}))
    assert brief.run_notes.postings_analysed == 120


def test_more_than_200_postings_are_split_and_merged():
    plan = FakeLLM().replies
    llm = FakeLLM()
    llm.replies = {**plan}
    _, _, result = start(llm, FakeJobs(lambda *_: make_postings(230)))
    batches = [user for schema, user in llm.calls if schema is BatchExtraction]
    assert len(batches) == 16
    assert result["brief"].run_notes.postings_analysed == 230


def test_no_postings_still_gives_an_honest_brief():
    brief = brief_from(FakeLLM(), FakeJobs(lambda *_: []))
    assert brief.run_notes.postings_fetched == 0
    assert brief.run_notes.times_broadened == 2
    assert brief.recommendations.salary_band is None
    assert {i.confidence for i in brief.insights} == {"Low"}


def test_bigger_job_added_when_widening_does_not_take_over_the_numbers():
    """Found in a live run, where a Data Analyst brief quoted the skills of Data Engineer ads."""

    def find(title, place):
        return make_postings(150 if title == "Business Analyst" else 20, title)

    brief = brief_from(FakeLLM(), FakeJobs(find))
    assert brief.run_notes.times_broadened == 1
    skills = [i for i in brief.insights if i.dimension == "skills"]
    assert "10 of 20 live ads" in skills[0].finding


def test_recommended_title_is_the_one_most_ads_use():
    def find(title, place):
        return make_postings(5 if title == "Business Analyst" else 28, title)

    brief = brief_from(FakeLLM(), FakeJobs(find))
    assert brief.recommendations.job_title == "Data Analyst"
    brief = brief_from(FakeLLM(), FakeJobs(lambda *_: []))
    assert brief.recommendations.job_title == "Data Analyst"


def test_skills_come_from_extracts_when_only_related_jobs_exist():
    def find(title, place):
        return make_postings(60, title) if title == "Business Analyst" else []

    brief = brief_from(FakeLLM(), FakeJobs(find))
    skills = [i for i in brief.insights if i.dimension == "skills"]
    assert "short extract" in skills[0].finding


def test_skill_check_failure_falls_back_to_extracts():
    from scout.adzuna import JobsApiError

    jobs = FakeJobs(plenty, find_skill=lambda _: JobsApiError("limit reached"))
    brief = brief_from(FakeLLM(), jobs)
    skills = [i for i in brief.insights if i.dimension == "skills"]
    assert "short extract" in skills[0].finding
    assert any("limit reached" in w for w in brief.run_notes.warnings)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10\N{EN DASH}20 an hour \N{EM DASH} good", "10 to 20 an hour, good"),
        ("Busy\x3b pay is high", "Busy, pay is high"),
        ("INR\N{NARROW NO-BREAK SPACE}900", "INR 900"),
    ],
)
def test_tidy(raw, expected):
    assert tidy(raw) == expected


def test_unsupported_numbers_ignores_separators():
    assert unsupported_numbers("Pay is 120,000.", "median 120000") == set()
    assert unsupported_numbers("Pay is 125,000.", "median 120000") == {"125000"}


def test_numbers_written_as_words_do_not_slip_through():
    assert unsupported_numbers("Seventy-nine ads, nearly half of them new", "79 ads") == {
        "seventy",
        "nine",
        "half",
    }
    assert unsupported_numbers("It is one of the top skills", "") == set()
