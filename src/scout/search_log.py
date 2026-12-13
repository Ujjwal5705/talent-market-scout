"""Reads the tool conversation, which is the record of every search in a run."""

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from scout.matching import dedupe, title_matches
from scout.schemas import Posting, SearchPlan


class SearchResult(BaseModel):
    """The full result of one tool call. Nodes read this, the model only sees a summary."""

    title: str
    location: str
    country: str
    max_days_old: int
    remote_only: bool = False
    total_matches: int = 0
    postings: list[Posting] = []
    error: str | None = None
    repeated: bool = False  # the model asked for a search it had already made

    @property
    def query(self) -> str:
        place = self.location or "whole country"
        remote = ", remote" if self.remote_only else ""
        return f"{self.title}{remote}, {place} ({self.country}), last {self.max_days_old} days"


def search_results(messages: list[AnyMessage]) -> list[SearchResult]:
    """Every search made so far. Artifacts come back as dicts after a checkpoint reload."""
    return [
        SearchResult.model_validate(m.artifact)
        for m in messages
        if isinstance(m, ToolMessage) and m.artifact
    ]


def relevant_postings(results: list[SearchResult], plan: SearchPlan) -> list[Posting]:
    """Unique postings whose title matches the plan."""
    found = [posting for result in results for posting in result.postings]
    return [p for p in dedupe(found) if title_matches(p.title, plan.titles)]


def current_round(messages: list[AnyMessage]) -> list[AnyMessage]:
    """The last instruction from us and everything after it."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


def titles_left(results: list[SearchResult], plan: SearchPlan) -> list[str]:
    """Titles in the plan that the given searches have not covered yet."""
    done = {r.title.lower() for r in results if not r.repeated}
    return [title for title in plan.titles if title.lower() not in done]


def main_search(messages: list[AnyMessage], plan: SearchPlan, widened: bool) -> SearchResult | None:
    """The search that speaks for the role, used for the skill counts and the number of live ads.

    It is the largest search in the latest round. Titles that were added when widening are other
    jobs, and often bigger ones, so they do not count here.
    """
    other_jobs = {title.lower() for title in plan.broader_titles} if widened else set()
    results = [
        r
        for r in search_results(current_round(messages))
        if r.total_matches and r.title.lower() not in other_jobs
    ]
    return max(results, key=lambda r: r.total_matches, default=None)
