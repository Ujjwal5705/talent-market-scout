"""The jobs API as a LangChain tool."""

from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel

from scout.adzuna import PAGE_SIZE, JobsApiError
from scout.context import ScoutContext
from scout.schemas import Posting

MAX_PAGES = 5


class SearchResult(BaseModel):
    """The full result of one tool call. Nodes read this, the model only sees a summary."""

    query: str
    total_matches: int = 0
    postings: list[Posting] = []
    error: str | None = None


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    location: str,
    country: str,
    max_days_old: int,
    pages: int,
    runtime: ToolRuntime[ScoutContext],
) -> tuple[str, SearchResult]:
    """Search live job postings on Adzuna.

    Args:
        title: One job title, for example "Data Analyst".
        location: City, state or region. Use an empty string for the whole country.
        country: Two letter country code in lower case, for example "in", "us" or "gb".
        max_days_old: Only return postings from the last N days.
        pages: How many pages of 50 postings to fetch, from 1 to 5.
    """
    pages = max(1, min(pages, MAX_PAGES))
    place = location or "whole country"
    result = SearchResult(query=f"{title}, {place} ({country}), last {max_days_old} days")
    for page in range(1, pages + 1):
        try:
            found = runtime.context.jobs.search(title, location, country, max_days_old, page)
        except JobsApiError as error:
            # Keep the pages we already have instead of losing the whole call
            result.error = str(error)
            break
        result.total_matches = max(result.total_matches, found.total)
        result.postings += found.postings
        if len(found.postings) < PAGE_SIZE:
            break
    return _summary(result), result


def _summary(result: SearchResult) -> str:
    """A short text for the model. Sending every posting back would burn the token allowance."""
    lines = []
    if result.error:
        lines.append(f"Search problem: {result.error}")
    lines.append(f"Fetched {len(result.postings)} of {result.total_matches} matches.")
    titles = list(dict.fromkeys(p.title for p in result.postings))[:5]
    if titles:
        lines.append("Example titles: " + " | ".join(titles))
    return "\n".join(lines)
