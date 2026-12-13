"""The typed state that every node reads from and writes to."""

from operator import add
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from scout.schemas import (
    AnalysedPosting,
    ClarifyingQuestion,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    QuestionAnswer,
    SearchPlan,
    SkillCount,
)


class ScoutState(TypedDict, total=False):
    # Input
    raw_request: str
    preferences: dict[str, str]  # loaded from long term memory, for example {"currency": "INR"}

    # Understanding the request
    request: HiringRequest
    questions: list[ClarifyingQuestion]  # empty means the request is clear
    answers: list[QuestionAnswer]

    # Gathering postings
    plan: SearchPlan
    messages: Annotated[list, add_messages]  # tool calling conversation with the jobs API
    postings: list[Posting]  # deduped across every search so far
    retries: int  # how many times the search was broadened

    # Analysis. Parallel batches all write here, so the lists are joined instead of replaced
    analysed: Annotated[list[AnalysedPosting], add]
    skill_counts: list[SkillCount]
    skill_postings: list[Posting]  # ads found by the skill check, kept as evidence
    stats: MarketStats

    # Output
    brief: MarketBrief
    assumptions: Annotated[list[str], add]
    warnings: Annotated[list[str], add]


class BatchInput(TypedDict):
    """What one parallel analysis branch receives through Send."""

    role: str
    postings: list[Posting]
