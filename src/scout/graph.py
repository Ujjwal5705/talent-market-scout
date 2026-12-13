"""The graph. Every routing decision is a small function in this file."""

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from scout.context import ScoutContext
from scout.nodes.gather import (
    MAX_CALLS_PER_ROUND,
    broaden,
    calls_this_round,
    collect,
    relevant_postings,
    run_tools,
    search_agent,
    search_results,
)
from scout.nodes.understand import (
    ask_user,
    check_request,
    merge_answers,
    plan_search,
    review_plan,
)
from scout.state import ScoutState

MIN_POSTINGS = 30
MAX_RETRIES = 2


def is_request_clear(state: ScoutState) -> Literal["ask_user", "plan_search"]:
    return "ask_user" if state["questions"] else "plan_search"


def needs_plan_review(
    state: ScoutState, runtime: Runtime[ScoutContext]
) -> Literal["review_plan", "search_agent"]:
    return "review_plan" if runtime.context.review_plan else "search_agent"


def did_model_call_a_tool(state: ScoutState) -> Literal["run_tools", "collect"]:
    return "run_tools" if state["messages"][-1].tool_calls else "collect"


def keep_searching(state: ScoutState) -> Literal["search_agent", "collect"]:
    """Skip another model call when the target is met or this round used up its calls."""
    found = len(relevant_postings(state["messages"], state["plan"]))
    done = found >= state["plan"].target_postings
    return (
        "collect"
        if done or calls_this_round(state["messages"]) >= MAX_CALLS_PER_ROUND
        else "search_agent"
    )


def enough_postings(state: ScoutState) -> Literal["broaden", "analyse", "stop"]:
    results = search_results(state["messages"])
    if not any(not r.error or r.postings for r in results):
        return "stop"  # every search failed, so there is no market to describe
    if len(state["postings"]) < MIN_POSTINGS and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    return "analyse"


def build_graph(checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None):
    graph = StateGraph(ScoutState, context_schema=ScoutContext)

    graph.add_node("check_request", check_request)
    graph.add_node("ask_user", ask_user)
    graph.add_node("merge_answers", merge_answers)
    graph.add_node("plan_search", plan_search)
    graph.add_node("review_plan", review_plan)
    graph.add_node("search_agent", search_agent)
    graph.add_node("run_tools", run_tools)
    graph.add_node("collect", collect)
    graph.add_node("broaden", broaden)

    graph.add_edge(START, "check_request")
    graph.add_conditional_edges("check_request", is_request_clear)
    graph.add_edge("ask_user", "merge_answers")
    graph.add_edge("merge_answers", "plan_search")
    graph.add_conditional_edges("plan_search", needs_plan_review)
    graph.add_edge("review_plan", "search_agent")
    graph.add_conditional_edges("search_agent", did_model_call_a_tool)
    graph.add_conditional_edges("run_tools", keep_searching)
    graph.add_conditional_edges(
        "collect", enough_postings, {"broaden": "broaden", "analyse": END, "stop": END}
    )
    graph.add_edge("broaden", "search_agent")

    return graph.compile(checkpointer=checkpointer or MemorySaver(), store=store)
