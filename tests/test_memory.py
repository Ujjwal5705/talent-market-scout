"""Preferences live in the store, so they have to survive a new thread and a restart."""

import pytest
from fakes import REQUEST, FakeJobs, FakeLLM, make_postings

from scout.context import ScoutContext
from scout.graph import build_graph, open_store
from scout.nodes import report
from scout.schemas import RequestCheck


@pytest.fixture(autouse=True)
def fixed_rate(monkeypatch):
    monkeypatch.setattr(report, "get_rate", lambda *_: (0.01, "2026-12-11"))


def run(store, thread, user="asha", currency=None):
    request = REQUEST.model_copy(update={"currency": currency})
    check = RequestCheck(request=request, is_clear=True, questions=[])
    jobs = FakeJobs(lambda *_: make_postings(40, salary_min=1_000_000))
    context = ScoutContext(llm=FakeLLM(replies={RequestCheck: check}), jobs=jobs, user_id=user)
    config = {"configurable": {"thread_id": thread}}
    result = build_graph(store=store).invoke({"raw_request": "x"}, config, context=context)
    return result["brief"]


def test_currency_is_remembered_after_a_restart(tmp_path):
    path = tmp_path / "memory.sqlite"
    first = run(open_store(path), "one", currency="USD")
    assert first.recommendations.salary_band.currency == "USD"
    assert first.recommendations.salary_band.median == 10_000

    second = run(open_store(path), "two")
    assert second.recommendations.salary_band.currency == "USD"
    assert any("remembered from an earlier run" in a for a in second.run_notes.assumptions)


def test_preferences_are_not_shared_between_users(tmp_path):
    store = open_store(tmp_path / "memory.sqlite")
    run(store, "one", user="asha", currency="USD")
    assert run(store, "two", user="ben").recommendations.salary_band.currency == "INR"
    assert run(store, "three", user="").recommendations.salary_band.currency == "INR"


def test_a_new_request_wins_over_memory(tmp_path):
    store = open_store(tmp_path / "memory.sqlite")
    run(store, "one", currency="USD")
    assert run(store, "two", currency="GBP").recommendations.salary_band.currency == "GBP"
    assert run(store, "three").recommendations.salary_band.currency == "GBP"


def test_missing_exchange_rate_falls_back_to_local_pay(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "get_rate", lambda *_: None)
    brief = run(open_store(tmp_path / "memory.sqlite"), "one", currency="USD")
    assert brief.recommendations.salary_band.currency == "INR"
    assert any("No exchange rate" in a for a in brief.run_notes.assumptions)
