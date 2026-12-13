import groq
import httpx
import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from scout.llm import MODELS, LLMError, ModelLane, ScoutLLM, _retry_after


class Answer(BaseModel):
    value: int


class FakeClock:
    """Time that only moves when something sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeModel:
    """Plays back a list of replies. An exception in the list is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def bind(self, **kwargs):
        self.settings = kwargs
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def good(value):
    return AIMessage(f'{{"value": {value}}}')


BAD = AIMessage('{"wrong": 1}')


def api_error(kind, status, **headers):
    request = httpx.Request("POST", "https://api.groq.com")
    return kind(
        "failed", response=httpx.Response(status, headers=headers, request=request), body={}
    )


def build(*models, budget=8_000):
    clock = FakeClock()
    lanes = [
        ModelLane(choice, model, budget, clock)
        for choice, model in zip(MODELS, models, strict=False)
    ]
    return ScoutLLM(lanes=lanes, sleep=clock.sleep), clock


def ask(llm, **kwargs):
    return llm.structured(Answer, "system", "user", **kwargs).value


def test_malformed_output_is_retried_with_the_reason():
    model = FakeModel(BAD, good(1))
    llm, _ = build(model, FakeModel())
    assert ask(llm) == 1
    assert "Field required" in model.seen[1][-1].content


def test_schema_and_effort_reach_the_model():
    model = FakeModel(good(1), good(1))
    llm, _ = build(model)
    ask(llm)
    assert model.settings["response_format"]["json_schema"]["strict"] is True
    assert model.settings["reasoning_effort"] == "medium"
    ask(llm, task="read")
    assert model.settings["reasoning_effort"] == "low"


def test_reply_that_was_cut_off_is_not_trusted():
    cut = AIMessage('{"value": 1}', response_metadata={"finish_reason": "length"})
    llm, _ = build(FakeModel(cut, good(2)), FakeModel())
    assert ask(llm) == 2


def test_falls_back_to_the_second_model_after_two_failures():
    llm, _ = build(FakeModel(BAD, BAD), FakeModel(good(2)))
    assert ask(llm) == 2


def test_long_rate_limit_moves_to_the_other_model():
    limited = FakeModel(api_error(groq.RateLimitError, 429, **{"retry-after": "600"}))
    llm, clock = build(limited, FakeModel(good(3)))
    assert ask(llm) == 3
    assert clock.sleeps == []


def test_short_rate_limit_waits_for_the_better_model():
    limited = FakeModel(api_error(groq.RateLimitError, 429, **{"retry-after": "5"}), good(4))
    llm, clock = build(limited, FakeModel())
    assert ask(llm) == 4
    assert sum(clock.sleeps) == 5


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("Please try again in 9.2s.", 9.2),
        ("Please try again in 1m30s.", 90),
        ("Please try again in 2h5m0.5s.", 7500.5),
        ("Please try again in 640ms.", 0.64),
        ("Slow down.", 10),
    ],
)
def test_wait_time_is_read_from_the_error_text(text, seconds):
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    error = groq.RateLimitError(text, response=response, body={})
    assert _retry_after(error) == pytest.approx(seconds)


def test_both_models_out_of_allowance_gives_a_clear_error():
    errors = [api_error(groq.RateLimitError, 429, **{"retry-after": "1800"}) for _ in range(2)]
    llm, _ = build(FakeModel(errors[0]), FakeModel(errors[1]))
    with pytest.raises(LLMError, match="30 minutes"):
        ask(llm)


def test_bad_key_fails_at_once():
    llm, _ = build(FakeModel(api_error(groq.AuthenticationError, 401)), FakeModel())
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        ask(llm)


def test_reading_spreads_over_both_models():
    first, second = FakeModel(good(2)), FakeModel(good(1), good(3))
    llm, clock = build(first, second, budget=1_000)
    assert [ask(llm, task="read", expected_output=900) for _ in range(3)] == [1, 2, 3]
    assert sum(clock.sleeps) > 0  # the third call waits for the refill


def test_waiting_call_moves_on_when_its_lane_gets_blocked_for_long():
    first, second = FakeModel(good(1)), FakeModel(good(2))
    llm, clock = build(first, second, budget=1_000)
    ask(llm, expected_output=900)  # the first model is now out of tokens for a while

    def sleep(seconds):
        clock.sleep(seconds)
        llm._lanes[0].block_for(3_600)  # another thread finds out about the daily limit

    llm._sleep = sleep
    assert ask(llm, expected_output=300) == 2
    assert clock.now < 60


def test_budget_is_corrected_with_real_usage():
    clock = FakeClock()
    lane = ModelLane(MODELS[0], None, 6_000, clock)
    assert lane.try_reserve(6_000)
    assert lane.wait_needed(3_000) == pytest.approx(30)
    lane.settle(booked=6_000, used=1_000)
    assert lane.wait_needed(3_000) == 0
