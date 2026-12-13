"""All LLM traffic goes through here.

Groq gives each model its own token allowance per minute, so we keep one lane per model.
A lane slows itself down before it hits the limit. When a model returns malformed output
or runs out of allowance, the next attempt can move to another lane.
"""

import json
import logging
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

import groq
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_json_schema
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelChoice:
    """A Groq model, how hard it thinks for each kind of call, and how long a reply may be."""

    name: str
    effort: str = "medium"
    light_effort: str = "low"
    max_output: int = 5_000  # the default of 2,048 cuts replies short without any error
    strict: bool = True  # Groq enforces the schema while the model writes


GPT_OSS_120B = ModelChoice("openai/gpt-oss-120b")
GPT_OSS_20B = ModelChoice("openai/gpt-oss-20b")
# A preview model with its own allowance. The free plan limits it to 1,000 output tokens a minute
# and refuses any request that could go over that. Strict mode makes it repeat itself, so it sees
# the schema in the prompt instead. Good at picking searches, not reliable at reading many ads
QWEN = ModelChoice(
    "qwen/qwen3.8-27b", effort="none", light_effort="none", max_output=1_000, strict=False
)
MODELS = (GPT_OSS_120B, GPT_OSS_20B, QWEN)

Task = Literal["write", "read", "search"]

# How many seconds of waiting it is worth to avoid a model for a task. The daily allowance of the
# best model is small, so reading ads goes to the 20B model first
AVOID_FOR_SECONDS: dict[Task, dict[ModelChoice, float]] = {
    "write": {GPT_OSS_120B: 0, GPT_OSS_20B: 20, QWEN: 60},
    "read": {GPT_OSS_20B: 0, GPT_OSS_120B: 2, QWEN: 60},
    "search": {QWEN: 0, GPT_OSS_20B: 2, GPT_OSS_120B: 5},
}

TOKENS_PER_MINUTE = 8_000
DEFAULT_WAIT_SECONDS = 10.0
MAX_ATTEMPTS = 6
MAX_FAILURES_PER_MODEL = 2
MAX_WAIT_SECONDS = 90  # longer than this means the daily allowance is gone
LONGEST_NAP_SECONDS = 2

TRANSIENT_ERRORS = (groq.APITimeoutError, groq.APIConnectionError, groq.InternalServerError)


class LLMError(Exception):
    """The model could not give a usable answer. The message is safe to show to the user."""


class MalformedOutput(Exception):
    """The reply cannot be used as it is."""


class ModelLane:
    """One model and its token budget. Safe to share between threads.

    Groq refills the allowance all the time instead of once a minute, so this works the same
    way. Each call books an estimate first and the booking is corrected with the real usage.
    """

    def __init__(self, choice: ModelChoice, model, budget: int, clock: Callable):
        self.choice = choice
        self.name = choice.name
        self.model = model
        self._budget = budget
        self._refill = budget / 60  # tokens per second
        self._clock = clock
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

    def try_reserve(self, tokens: int) -> bool:
        """Book the tokens if they fit right now."""
        with self._lock:
            if self._wait_needed(tokens) > 0:
                return False
            self._free -= tokens
            return True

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
        self._sleep = sleep
        self.tokens_used: dict[str, int] = defaultdict(int)
        self._lanes = lanes or [
            ModelLane(
                choice,
                ChatGroq(
                    model=choice.name,
                    api_key=api_key,
                    temperature=0,
                    max_tokens=choice.max_output,
                    max_retries=0,  # retries are handled here, so the SDK must not add its own
                    timeout=60,
                ),
                TOKENS_PER_MINUTE,
                clock,
            )
            for choice in MODELS
        ]

    def structured(
        self,
        schema: type[T],
        system: str,
        user: str,
        *,
        expected_output: int = 800,
        task: Task = "write",
    ) -> T:
        """Return a filled in schema. The task decides which model is preferred."""

        outline = json.dumps(schema.model_json_schema(), separators=(",", ":"))

        def call(lane: ModelLane, problem: str) -> tuple[T, AIMessage]:
            shape = "" if lane.choice.strict else f"\n\nReply with JSON for this schema.\n{outline}"
            messages = [SystemMessage(system + shape), HumanMessage(user)]
            if problem:
                messages.append(HumanMessage(f"Your last reply was rejected. {problem} Try again."))
            # with_structured_output would be shorter, but it ignores the effort setting, and
            # that one decides how many batches fit in the free allowance
            raw = lane.model.bind(
                response_format=_json_format(schema, lane.choice.strict),
                reasoning_effort=lane.choice.effort
                if task == "write"
                else lane.choice.light_effort,
            ).invoke(messages)
            if raw.response_metadata.get("finish_reason") == "length":
                raise MalformedOutput("It was cut off because it was too long. Be brief.")
            return schema.model_validate_json(raw.content), raw

        size = len(system) + len(user) + len(outline)
        return self._run(call, size // 4 + expected_output, task)

    def call_tools(self, messages: list[BaseMessage], tools: list, *, force: bool) -> AIMessage:
        """Let the model decide which tool to call. With force it has to call one."""

        def call(lane: ModelLane, problem: str) -> tuple[AIMessage, AIMessage]:
            extra = [HumanMessage(f"That tool call was rejected. {problem}")] if problem else []
            bound = lane.model.bind_tools(
                tools,
                tool_choice="any" if force else "auto",
                reasoning_effort=lane.choice.light_effort,
            )
            reply = bound.invoke([*messages, *extra])
            return reply, reply

        size = sum(len(str(m.content)) for m in messages)
        return self._run(call, size // 4 + 500, "search")

    def _run(self, call: Callable, tokens: int, task: Task):
        failures: dict[str, int] = defaultdict(int)
        problem = ""
        for _ in range(MAX_ATTEMPTS):
            lane = self._wait_for_lane(tokens, task, failures)
            try:
                answer, raw = call(lane, problem)
                used = (getattr(raw, "usage_metadata", None) or {}).get("total_tokens", tokens)
                lane.settle(tokens, used)
                log.info("%s used %d tokens, %d booked", lane.name, used, tokens)
                self.tokens_used[lane.name] += used
                return answer
            except groq.RateLimitError as error:
                wait = _retry_after(error)
                log.info("%s is rate limited for %.0f seconds", lane.name, wait)
                lane.block_for(wait)
            except TRANSIENT_ERRORS as error:
                log.info("%s had a connection problem: %s", lane.name, type(error).__name__)
                failures[lane.name] += 1
            except (
                MalformedOutput,
                OutputParserException,
                ValidationError,
                groq.BadRequestError,
            ) as error:
                failures[lane.name] += 1
                problem = str(error)[:300]
                log.info("%s gave a bad reply: %s", lane.name, problem)
            except (groq.AuthenticationError, groq.PermissionDeniedError) as error:
                raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in .env") from error
            except groq.APIStatusError:  # for example 413 when a request is too large
                failures[lane.name] += 1
        raise LLMError("The model kept failing after several tries. Please run it again.")

    def _wait_for_lane(self, tokens: int, task: Task, failures: dict[str, int]) -> ModelLane:
        """Wait until a model has room and book it.

        The choice is made again after every short nap. Parallel batches would otherwise all line
        up behind one model while another one is free.
        """

        def cost(lane: ModelLane) -> tuple[bool, float]:
            broken = failures[lane.name] >= MAX_FAILURES_PER_MODEL
            return broken, lane.wait_needed(tokens) + AVOID_FOR_SECONDS[task][lane.choice]

        while True:
            lane = min(self._lanes, key=cost)
            if lane.try_reserve(tokens):
                return lane
            wait = lane.wait_needed(tokens)
            if wait > MAX_WAIT_SECONDS:
                minutes = round(wait / 60)
                raise LLMError(
                    f"The Groq allowance is used up. Try again in about {minutes} minutes."
                )
            self._sleep(min(max(wait, 0.05), LONGEST_NAP_SECONDS))


def _json_format(schema: type[BaseModel], strict: bool) -> dict:
    """Turn a Pydantic model into the response format Groq expects."""
    json_schema = convert_to_json_schema(schema, strict=True)
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": strict},
    }


def _retry_after(error: groq.RateLimitError) -> float:
    """Seconds to wait. Groq often gives this only in the text, as in 'try again in 1m2.5s'."""
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        found = re.search(
            r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", str(error)
        )
    if not found or not any(found.groups()):
        return DEFAULT_WAIT_SECONDS
    hours, minutes, amount, unit = found.groups()
    seconds = float((amount or "0").rstrip(".")) / (1_000 if unit == "ms" else 1)
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + seconds
