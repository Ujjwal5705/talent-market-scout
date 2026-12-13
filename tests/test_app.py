"""Drives the real web app with Streamlit's test runner and offline stand ins."""

from pathlib import Path

import pytest
import streamlit as st
from fakes import QUESTIONS, FakeJobs, FakeLLM, make_postings
from streamlit.testing.v1 import AppTest

from scout import config
from scout.context import ScoutContext
from scout.llm import LLMError
from scout.schemas import AnswerMerge

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def open_app(monkeypatch, tmp_path):
    def build(llm):
        st.cache_resource.clear()
        jobs = FakeJobs(lambda *_: make_postings(60))
        monkeypatch.setattr(config, "load_context", lambda **_: ScoutContext(llm=llm, jobs=jobs))
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("APP_PASSCODE", raising=False)
        return AppTest.from_file(APP, default_timeout=30).run()

    return build


def submit(app, label):
    next(b for b in app.button if b.label == label).click()
    app.run()
    assert not app.exception
    return app


def page_text(app):
    return " ".join(m.value for m in app.markdown)


def test_clear_request_goes_straight_to_the_brief(open_app):
    app = open_app(FakeLLM())
    app.text_input[0].input("Data Analyst, Bangalore")
    submit(app, "Write the brief")
    assert "# Talent market brief: Data Analyst, Bangalore" in page_text(app)


def test_questions_are_shown_and_answers_reach_the_agent(open_app):
    llm = FakeLLM(QUESTIONS)
    app = open_app(llm)
    app.text_input[0].input("Engineer, Texas")
    submit(app, "Write the brief")
    assert [r.label for r in app.radio] == ["Which kind?", "Where?"]
    app.radio[0].set_value("Civil")
    app.radio[1].set_value("Something else")
    app.text_input(key="own-1").input("Dallas")
    submit(app, "Continue")
    merge_prompt = next(user for schema, user in llm.calls if schema is AnswerMerge)
    assert "A: Civil" in merge_prompt
    assert "A: Dallas" in merge_prompt
    assert "Talent market brief" in page_text(app)


def test_plan_can_be_edited(open_app):
    app = open_app(FakeLLM())
    app.text_input[0].input("Data Analyst, Bangalore")
    app.checkbox[0].check()
    submit(app, "Write the brief")
    app.text_input[0].input("Pune")
    submit(app, "Start the search")
    assert "Data Analyst, Pune (in)" in page_text(app)


def test_run_continues_after_the_model_was_unavailable(open_app):
    llm = FakeLLM(QUESTIONS)
    working = llm.replies[AnswerMerge]
    llm.replies[AnswerMerge] = LLMError("allowance used up")
    app = open_app(llm)
    app.text_input[0].input("Engineer, Texas")
    submit(app, "Write the brief")
    submit(app, "Continue")
    assert "allowance used up" in app.error[0].value
    llm.replies[AnswerMerge] = working
    submit(app, "Continue from the last step")
    assert "Talent market brief" in page_text(app)
    assert "Answer: Software" in page_text(app)  # the earlier answers were kept


def test_passcode_blocks_the_form(open_app, monkeypatch):
    app = open_app(FakeLLM())
    monkeypatch.setenv("APP_PASSCODE", "let-me-in")
    app.run()
    assert not app.button
    app.text_input[0].input("wrong").run()
    assert app.error
    app.text_input[0].input("let-me-in").run()
    assert [b.label for b in app.button] == ["Write the brief"]
