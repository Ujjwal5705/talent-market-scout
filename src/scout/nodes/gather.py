"""Nodes that collect postings with tool calls and widen the search when needed."""

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from scout.context import ScoutContext
from scout.matching import dedupe, title_matches
from scout.prompts import SEARCH_AGENT
from scout.schemas import Posting, SearchPlan
from scout.state import ScoutState
from scout.tools import SearchResult, search_jobs

MAX_CALLS_PER_ROUND = 5

run_tools = ToolNode([search_jobs], name="run_tools")


def search_results(messages: list[AnyMessage]) -> list[SearchResult]:
    """Every search made so far, read from the tool messages."""
    return [m.artifact for m in messages if isinstance(m, ToolMessage) and m.artifact]


def relevant_postings(messages: list[AnyMessage], plan: SearchPlan) -> list[Posting]:
    """Unique postings whose title matches the plan."""
    found = [p for result in search_results(messages) for p in result.postings]
    return [p for p in dedupe(found) if title_matches(p.title, plan.titles)]


def calls_this_round(messages: list[AnyMessage]) -> int:
    """Tool calls since the last instruction from us."""
    count = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        count += isinstance(message, ToolMessage)
    return count


def search_agent(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Let the model pick the next search. The first move of a round has to be a tool call."""
    messages = state.get("messages") or []
    opening = []
    if not messages:
        opening = [SystemMessage(SEARCH_AGENT), HumanMessage(_describe(state["plan"]))]
    conversation = [*messages, *opening]
    reply = runtime.context.llm.call_tools(
        conversation, [search_jobs], force=isinstance(conversation[-1], HumanMessage)
    )
    return {"messages": [*opening, reply]}


def _describe(plan: SearchPlan) -> str:
    return (
        f"Titles: {', '.join(plan.titles)}\n"
        f"Location: {plan.location or 'whole country'}\n"
        f"Country: {plan.country}\n"
        f"Posted in the last {plan.max_days_old} days\n"
        f"Target: {plan.target_postings} postings"
    )


def collect(state: ScoutState) -> dict:
    """Merge every search into one clean list and note anything that went wrong."""
    postings = relevant_postings(state["messages"], state["plan"])
    errors = {r.error for r in search_results(state["messages"]) if r.error}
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
        titles = list(dict.fromkeys([*plan.titles, *plan.broader_titles]))
        days = min(max(plan.max_days_old * 2, 60), 180)
        wider = plan.model_copy(update={"titles": titles, "max_days_old": days})
        change = f"added the titles {', '.join(plan.broader_titles) or 'none'} and used {days} days"
    else:
        # When the plan has no wider area, or is already using it, go to the whole country
        area = "" if plan.broader_location == plan.location else plan.broader_location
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
