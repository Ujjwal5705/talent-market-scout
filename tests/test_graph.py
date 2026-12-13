import pytest
from fakes import PLAN, QUESTIONS, REQUEST, FakeJobs, FakeLLM, make_postings
from langgraph.types import Command

from scout.adzuna import JobsApiError
from scout.context import ScoutContext
from scout.graph import build_graph
from scout.schemas import AnswerMerge, RequestCheck
from scout.search_log import search_results

CONFIG = {"configurable": {"thread_id": "test"}}


def start(llm, jobs, **context):
    """Run until the end or the first pause. Returns the graph, context and result."""
    graph, ctx = build_graph(), ScoutContext(llm=llm, jobs=jobs, **context)
    return graph, ctx, graph.invoke({"raw_request": "anything"}, CONFIG, context=ctx)


def plenty(title, place):
    return make_postings(120)


def test_clear_request_never_pauses():
    _, _, result = start(FakeLLM(), FakeJobs(plenty))
    assert "__interrupt__" not in result
    assert len(result["postings"]) == 120
    assert result.get("retries", 0) == 0


def test_saved_run_can_be_read_back_from_the_checkpoint():
    graph, _, _ = start(FakeLLM(), FakeJobs(plenty))
    saved = graph.get_state(CONFIG).values
    assert saved["plan"] == PLAN
    assert len(saved["postings"]) == 120
    assert search_results(saved["messages"])[0].title == "Data Analyst"


def test_model_is_told_how_far_it_is():
    plan = PLAN.model_copy(update={"titles": ["Data Analyst", "Reporting Analyst"]})
    jobs = FakeJobs(lambda title, place: make_postings(20, title))
    _, _, result = start(FakeLLM(plan=plan), jobs)
    first = next(m for m in result["messages"] if m.type == "tool")
    assert "Relevant and unique so far: 20 of 100." in first.content
    assert "Titles not searched yet: Reporting Analyst." in first.content


def test_titles_wider_than_the_role_are_dropped():
    plan = PLAN.model_copy(update={"titles": ["Analyst", "Data Analyst", "Insights Analyst"]})
    _, _, result = start(FakeLLM(plan=plan), FakeJobs(plenty))
    assert result["plan"].titles == ["Data Analyst", "Insights Analyst"]


def test_search_fetches_what_is_missing_even_when_the_model_asks_for_less():
    _, _, result = start(FakeLLM(max_results=50), FakeJobs(plenty))
    assert len(result["postings"]) == 100


def test_repeated_search_does_not_hit_the_api_again():
    class Stubborn(FakeLLM):
        def call_tools(self, messages, tools, *, force):
            reply = super().call_tools(messages[:2], tools, force=force)
            reply.tool_calls[0]["id"] = f"call-{self.tool_rounds}"
            return reply

    jobs = FakeJobs(lambda *_: make_postings(40))
    _, _, result = start(Stubborn(), jobs)
    assert len(jobs.searches) == 1
    assert len(result["postings"]) == 40


def test_unclear_request_pauses_and_resumes_on_the_same_thread():
    llm, jobs = FakeLLM(QUESTIONS), FakeJobs(plenty)
    graph, ctx, result = start(llm, jobs)
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "clarify"
    assert [q["question"] for q in payload["questions"]] == ["Which kind?", "Where?"]
    assert jobs.searches == []

    result = graph.invoke(Command(resume=["Software", "Austin"]), CONFIG, context=ctx)
    assert [a.answer for a in result["answers"]] == ["Software", "Austin"]
    assert len(result["postings"]) == 120
    # The request was checked once, so resuming did not start over
    assert [schema for schema, _ in llm.calls].count(RequestCheck) == 1
    merge_prompt = next(user for schema, user in llm.calls if schema is AnswerMerge)
    assert "A: Austin" in merge_prompt


@pytest.mark.parametrize("reply", ["", [], ["Software"]])
def test_missing_answers_do_not_break_the_run(reply):
    graph, ctx, _ = start(FakeLLM(QUESTIONS), FakeJobs(plenty))
    result = graph.invoke(Command(resume=reply), CONFIG, context=ctx)
    assert result["answers"][-1].answer == "No answer"
    assert result["postings"]


def test_plan_can_be_edited_before_searching():
    jobs = FakeJobs(plenty)
    graph, ctx, result = start(FakeLLM(), jobs, review_plan=True)
    assert result["__interrupt__"][0].value["type"] == "review_plan"
    assert jobs.searches == []
    result = graph.invoke(Command(resume={"location": "Pune"}), CONFIG, context=ctx)
    assert result["plan"].location == "Pune"
    assert jobs.searches[0][1] == "Pune"


def test_plan_can_be_approved_as_it_is():
    graph, ctx, _ = start(FakeLLM(), FakeJobs(plenty), review_plan=True)
    result = graph.invoke(Command(resume="approve"), CONFIG, context=ctx)
    assert result["plan"] == PLAN
    assert result["postings"]


def test_broken_plan_edits_fall_back_to_the_original():
    graph, ctx, _ = start(FakeLLM(), FakeJobs(plenty), review_plan=True)
    result = graph.invoke(Command(resume={"max_days_old": "soon"}), CONFIG, context=ctx)
    assert result["plan"] == PLAN
    assert "original plan was used" in result["warnings"][0]


def test_too_few_postings_broadens_twice_then_continues():
    jobs = FakeJobs(lambda title, place: make_postings(3, title))
    _, _, result = start(FakeLLM(), jobs)
    assert result["retries"] == 2
    assert result["plan"].location == "Karnataka"
    assert {p.title for p in result["postings"]} == {"Data Analyst", "Business Analyst"}
    assert len(result["assumptions"]) == 2


def test_every_title_is_searched_again_after_broadening():
    jobs = FakeJobs(lambda title, place: make_postings(3, title))
    start(FakeLLM(), jobs)
    assert [(title, place) for title, place, _ in jobs.searches] == [
        ("Data Analyst", "Bangalore"),
        ("Data Analyst", "Bangalore"),  # same title, wider date range
        ("Business Analyst", "Bangalore"),
        ("Data Analyst", "Karnataka"),
        ("Business Analyst", "Karnataka"),
    ]


def test_whole_country_search_widens_the_dates_instead():
    plan = PLAN.model_copy(update={"location": "", "broader_location": ""})
    jobs = FakeJobs(lambda title, place: make_postings(3, title))
    _, _, result = start(FakeLLM(plan=plan), jobs)
    assert result["plan"].max_days_old == 180
    assert len(jobs.searches) == 5  # no search was made twice


@pytest.mark.parametrize(("country", "asks"), [("uk", False), ("gb", False), ("ae", True)])
def test_only_unsupported_countries_lead_to_a_question(country, asks):
    request = REQUEST.model_copy(update={"country": country})
    check = RequestCheck(request=request, is_clear=True, questions=[])
    _, _, result = start(FakeLLM(replies={RequestCheck: check}), FakeJobs(plenty))
    assert ("__interrupt__" in result) is asks


def test_broadening_stops_once_there_are_enough():
    def find(title, place):
        return make_postings(60 if title == "Business Analyst" else 2, title)

    _, _, result = start(FakeLLM(), FakeJobs(find))
    assert result["retries"] == 1
    assert len(result["postings"]) == 62


def test_jobs_api_down_stops_without_crashing():
    _, _, result = start(FakeLLM(), FakeJobs(lambda *_: JobsApiError("it is down")))
    assert result["postings"] == []
    assert "it is down" in result["warnings"][0]
    assert result.get("retries", 0) == 0


def test_no_postings_at_all_still_finishes():
    _, _, result = start(FakeLLM(), FakeJobs(lambda *_: []))
    assert result["postings"] == []
    assert result["retries"] == 2
    assert result["plan"].location == ""  # nothing nearby, so the whole country was tried
