"""Nodes that collect postings with tool calls and widen the search when needed."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from scout.context import ScoutContext
from scout.prompts import SEARCH_AGENT
from scout.schemas import SearchPlan
from scout.search_log import current_round, relevant_postings, search_results
from scout.state import ScoutState
from scout.tools import search_jobs

VERY_FEW = 5
MAX_DAYS = 180

run_tools = ToolNode([search_jobs], name="run_tools")


def search_agent(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Let the model pick the next search. The graph decides when the searching stops."""
    opening = []
    if not state.get("messages"):
        opening = [HumanMessage(_describe(state["plan"]))]
    # Older rounds are left out. The current plan and the tool replies already cover them
    recent = current_round([*(state.get("messages") or []), *opening])
    reply = runtime.context.llm.call_tools(
        [SystemMessage(SEARCH_AGENT), *recent], [search_jobs], force=True
    )
    return {"messages": [*opening, reply]}


def _describe(plan: SearchPlan) -> str:
    return (
        f"Titles: {', '.join(plan.titles)}\n"
        f"Location: {plan.location or 'whole country'}\n"
        f"Country: {plan.country}\n"
        f"Posted in the last {plan.max_days_old} days\n"
        f"Remote only: {'yes' if plan.remote_only else 'no'}\n"
        f"Target: {plan.target_postings} postings"
    )


def collect(state: ScoutState) -> dict:
    """Merge every search into one clean list and note anything that went wrong."""
    results = search_results(state["messages"])
    postings = relevant_postings(results, state["plan"])
    errors = {r.error for r in results if r.error}
    known = set(state.get("warnings") or [])
    return {
        "postings": postings,
        "warnings": [
            w for e in sorted(errors) if (w := f"A search had a problem. {e}") not in known
        ],
    }


def broaden(state: ScoutState) -> dict:
    """Widen the search. Titles and dates first, then the area."""
    plan, retries = state["plan"], state.get("retries", 0) + 1
    found = len(state["postings"])
    if retries == 1:
        own = {title.lower() for title in plan.titles}
        new = [title for title in plan.broader_titles if title.lower() not in own]
        days = min(max(plan.max_days_old * 2, 60), MAX_DAYS)
        wider = plan.model_copy(
            update={"titles": [*plan.titles, *new], "broader_titles": new, "max_days_old": days}
        )
        change = f"added the titles {', '.join(new) or 'none'} and used {days} days"
    elif not plan.location:
        # The whole country is already covered, so only the date range can grow
        days = MAX_DAYS
        wider = plan.model_copy(update={"max_days_old": days})
        change = f"used ads from the last {days} days"
    else:
        # With next to nothing found, or no wider area in the plan, use the whole country
        same_area = plan.broader_location == plan.location
        area = "" if same_area or found < VERY_FEW else plan.broader_location
        wider = plan.model_copy(update={"location": area})
        change = f"widened the area to {area or 'the whole country'}"
    note = f"Only {found} relevant postings were found, so the agent {change}."
    return {
        "plan": wider,
        "retries": retries,
        "assumptions": [note],
        "messages": [
            HumanMessage(f"Too few postings. Search again with this plan.\n{_describe(wider)}")
        ],
    }
