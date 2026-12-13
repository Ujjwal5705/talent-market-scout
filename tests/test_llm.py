import groq
import httpx
import pytest
from pydantic import BaseModel

from scout.llm import LLMError, ModelLane, ScoutLLM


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

    def with_structured_output(self, *args, **kwargs):
        return self

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def good(value):
    return {"raw": None, "parsed": Answer(value=value), "parsing_error": None}


BAD = {"raw": None, "parsed": None, "parsing_error": "value is missing"}


def api_error(kind, status, **headers):
    request = httpx.Request("POST", "https://api.groq.com")
    return kind(
        "failed", response=httpx.Response(status, headers=headers, request=request), body={}
    )


def build(*models, budget=8_000):
    clock = FakeClock()
    lanes = [ModelLane(f"m{i}", m, budget, clock, clock.sleep) for i, m in enumerate(models)]
    return ScoutLLM(lanes=lanes), clock


def ask(llm, **kwargs):
    return llm.structured(Answer, "system", "user", **kwargs).value


def test_malformed_output_is_retried_with_the_reason():
    model = FakeModel(BAD, good(1))
    llm, _ = build(model, FakeModel())
    assert ask(llm) == 1
    assert "value is missing" in model.seen[1][-1].content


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
    assert clock.sleeps == [5]


def test_both_models_out_of_allowance_gives_a_clear_error():
    errors = [api_error(groq.RateLimitError, 429, **{"retry-after": "1800"}) for _ in range(2)]
    llm, _ = build(FakeModel(errors[0]), FakeModel(errors[1]))
    with pytest.raises(LLMError, match="30 minutes"):
        ask(llm)


def test_bad_key_fails_at_once():
    llm, _ = build(FakeModel(api_error(groq.AuthenticationError, 401)), FakeModel())
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        ask(llm)


def test_bulk_calls_spread_over_both_models():
    first, second = FakeModel(good(1), good(3)), FakeModel(good(2))
    llm, clock = build(first, second, budget=1_000)
    assert [ask(llm, bulk=True, expected_output=900) for _ in range(3)] == [1, 2, 3]
    assert len(clock.sleeps) == 1  # the third call waits for the refill


def test_budget_is_corrected_with_real_usage():
    clock = FakeClock()
    lane = ModelLane("m", None, 6_000, clock, clock.sleep)
    lane.reserve(6_000)
    assert lane.wait_needed(3_000) == pytest.approx(30)
    lane.settle(booked=6_000, used=1_000)
    assert lane.wait_needed(3_000) == 0
