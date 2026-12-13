"""The jobs API as a LangChain tool."""

from math import ceil

from langchain.tools import ToolRuntime, tool

from scout.adzuna import PAGE_SIZE, JobsApiError
from scout.context import ScoutContext
from scout.search_log import (
    SearchResult,
    current_round,
    relevant_postings,
    search_results,
    titles_left,
)

MAX_RESULTS = 250


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    location: str,
    country: str,
    max_days_old: int,
    runtime: ToolRuntime[ScoutContext],
    max_results: int = 100,
    remote_only: bool = False,
) -> tuple[str, SearchResult]:
    """Search live job postings on Adzuna.

    Args:
        title: One job title, for example "Data Analyst".
        location: City, state or region. Use an empty string for the whole country.
        country: Two letter country code in lower case, for example "in", "us" or "gb".
        max_days_old: Only return postings from the last N days.
        max_results: How many postings to fetch for this title, from 50 to 250.
        remote_only: True to keep only ads that mention remote work.
    """
    result = SearchResult(
        title=title,
        location=location,
        country=country,
        max_days_old=max_days_old,
        remote_only=remote_only,
    )
    earlier = search_results(runtime.state["messages"])
    if any(r.query.lower() == result.query.lower() for r in earlier):
        result.repeated = True
        return _summary(result, runtime.state), result

    # The model sometimes asks for fewer postings than are still missing from the target
    plan = runtime.state["plan"]
    missing = plan.target_postings - len(relevant_postings(earlier, plan))
    wanted = min(max(max_results, missing, PAGE_SIZE), MAX_RESULTS)
    for page in range(1, ceil(wanted / PAGE_SIZE) + 1):
        try:
            found = runtime.context.jobs.search(
                title, location, country, max_days_old, page, remote_only=remote_only
            )
        except JobsApiError as error:
            # Keep the pages we already have instead of losing the whole call
            result.error = str(error)
            break
        result.total_matches = max(result.total_matches, found.total)
        result.postings += found.postings
        if len(found.postings) < PAGE_SIZE:
            break
    return _summary(result, runtime.state), result


def _summary(result: SearchResult, state: dict) -> str:
    """A short progress note for the model.

    Sending every posting back would burn the token allowance. Without the progress line the
    model tends to stop after the first title.
    """
    lines = []
    if result.error:
        lines.append(f"Search problem: {result.error}")
    if result.repeated:
        lines.append("You already made this search, so it was skipped. Try another title.")
    else:
        lines.append(f"Fetched {len(result.postings)} of {result.total_matches} matches.")

    plan, messages = state["plan"], state["messages"]
    relevant = len(relevant_postings([*search_results(messages), result], plan))
    lines.append(f"Relevant and unique so far: {relevant} of {plan.target_postings}.")
    left = titles_left([*search_results(current_round(messages)), result], plan)
    lines.append(f"Titles not searched yet: {', '.join(left) or 'none'}.")
    return "\n".join(lines)
