"""All LLM traffic goes through here.

Groq gives each model its own token allowance per minute, so we keep one lane per model.
A lane slows itself down before it hits the limit. When a model returns malformed output
or runs out of allowance, the next attempt can move to the other lane.
"""

import threading
import time
from collections import defaultdict
from collections.abc import Callable
from typing import TypeVar

import groq
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# Order matters. The first model is preferred for reasoning, the second is the fallback
MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
TOKENS_PER_MINUTE = 8_000
MAX_ATTEMPTS = 5
MAX_FAILURES_PER_MODEL = 2
MAX_WAIT_SECONDS = 90  # longer than this means the daily allowance is gone
PATIENCE_SECONDS = 20  # a reasoning call waits this long for the better model

TRANSIENT_ERRORS = (groq.APITimeoutError, groq.APIConnectionError, groq.InternalServerError)


class LLMError(Exception):
    """The model could not give a usable answer. The message is safe to show to the user."""


class MalformedOutput(Exception):
    """The reply did not match the schema."""


class ModelLane:
    """One model and its token budget. Safe to share between threads.

    Groq refills the allowance all the time instead of once a minute, so this works the same
    way. Each call books an estimate first and the booking is corrected with the real usage.
    """

    def __init__(self, name: str, model, budget: int, clock: Callable, sleep: Callable):
        self.name = name
        self.model = model
        self._budget = budget
        self._refill = budget / 60  # tokens per second
        self._clock = clock
        self._sleep = sleep
        self._free = float(budget)
        self._updated = clock()
        self._blocked_until = 0.0
        self._lock = threading.Lock()

    def wait_needed(self, tokens: int) -> float:
        """Seconds until this many tokens fit in the budget."""
        with self._lock:
            return self._wait_needed(tokens)

    def _wait_needed(self, tokens: int) -> float:
        now = self._clock()
        self._free = min(self._budget, self._free + (now - self._updated) * self._refill)
        self._updated = now
        refill = (min(tokens, self._budget) - self._free) / self._refill
        return max(0.0, refill, self._blocked_until - now)

    def reserve(self, tokens: int) -> None:
        """Wait until the tokens fit, then book them."""
        while True:
            with self._lock:
                wait = self._wait_needed(tokens)
                if wait <= 0.01:
                    self._free -= tokens
                    return
            self._sleep(wait)

    def settle(self, booked: int, used: int) -> None:
        """Replace the estimate with what the call really used."""
        with self._lock:
            self._free += booked - used

    def block_for(self, seconds: float) -> None:
        with self._lock:
            self._blocked_until = max(self._blocked_until, self._clock() + seconds)


class ScoutLLM:
    def __init__(
        self,
        api_key: str | None = None,
        lanes: list[ModelLane] | None = None,
        clock: Callable = time.monotonic,
        sleep: Callable = time.sleep,
    ):
        self.tokens_used: dict[str, int] = defaultdict(int)
        self._lanes = lanes or [
            ModelLane(
                name,
                # Retries are handled here, so the SDK must not add its own on top
                ChatGroq(model=name, api_key=api_key, temperature=0, max_retries=0, timeout=60),
                TOKENS_PER_MINUTE,
                clock,
                sleep,
            )
            for name in MODELS
        ]

    def structured(
        self,
        schema: type[T],
        system: str,
        user: str,
        *,
        expected_output: int = 800,
        bulk: bool = False,
    ) -> T:
        """Return a filled in schema. Bulk calls use whichever model is free first."""

        def call(lane: ModelLane, problem: str) -> tuple[T, AIMessage]:
            messages = [SystemMessage(system), HumanMessage(user)]
            if problem:
                messages.append(HumanMessage(f"Your last reply was rejected. {problem} Try again."))
            runnable = lane.model.with_structured_output(
                schema, method="json_schema", strict=True, include_raw=True
            ).bind(reasoning_effort="low" if bulk else "medium")
            reply = runnable.invoke(messages)
            if reply["parsed"] is None:
                raise MalformedOutput(f"It did not match the schema: {reply['parsing_error']}")
            return reply["parsed"], reply["raw"]

        size = len(system) + len(user) + len(str(schema.model_json_schema()))
        return self._run(call, size // 4 + expected_output, bulk)

    def call_tools(self, messages: list[BaseMessage], tools: list, *, force: bool) -> AIMessage:
        """Let the model decide which tool to call. With force it has to call one.

        Picking the next search is an easy decision, so either model may do it.
        """

        def call(lane: ModelLane, problem: str) -> tuple[AIMessage, AIMessage]:
            extra = [HumanMessage(f"That tool call was rejected. {problem}")] if problem else []
            bound = lane.model.bind_tools(
                tools, tool_choice="any" if force else "auto", reasoning_effort="low"
            )
            reply = bound.invoke([*messages, *extra])
            return reply, reply

        size = sum(len(str(m.content)) for m in messages)
        return self._run(call, size // 4 + 500, bulk=True)

    def _run(self, call: Callable, tokens: int, bulk: bool):
        failures: dict[str, int] = defaultdict(int)
        problem = ""
        for _ in range(MAX_ATTEMPTS):
            lane = self._pick_lane(tokens, bulk, failures)
            lane.reserve(tokens)
            try:
                answer, raw = call(lane, problem)
                used = (getattr(raw, "usage_metadata", None) or {}).get("total_tokens", tokens)
                lane.settle(tokens, used)
                self.tokens_used[lane.name] += used
                return answer
            except groq.RateLimitError as error:
                lane.block_for(_retry_after(error))
            except TRANSIENT_ERRORS:
                failures[lane.name] += 1
            except (
                MalformedOutput,
                OutputParserException,
                ValidationError,
                groq.BadRequestError,
            ) as error:
                failures[lane.name] += 1
                problem = str(error)[:300]
            except (groq.AuthenticationError, groq.PermissionDeniedError) as error:
                raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in .env") from error
            except groq.APIStatusError:  # for example 413 when a request is too large
                failures[lane.name] += 1
        raise LLMError("The model kept failing after several tries. Please run it again.")

    def _pick_lane(self, tokens: int, bulk: bool, failures: dict[str, int]) -> ModelLane:
        def cost(lane: ModelLane) -> tuple:
            wait = lane.wait_needed(tokens)
            broken = failures[lane.name] >= MAX_FAILURES_PER_MODEL
            return (broken, wait if bulk else wait > PATIENCE_SECONDS)

        lane = min(self._lanes, key=cost)  # ties go to the first lane, which is the better model
        wait = lane.wait_needed(tokens)
        if wait > MAX_WAIT_SECONDS:
            minutes = round(wait / 60)
            raise LLMError(f"The Groq allowance is used up. Try again in about {minutes} minutes.")
        return lane


def _retry_after(error: groq.RateLimitError) -> float:
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return 10.0
