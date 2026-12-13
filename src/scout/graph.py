"""The graph. Every routing decision is a small function in this file."""

import inspect
import sqlite3
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Send
from pydantic import BaseModel

from scout import schemas
from scout.context import ScoutContext
from scout.nodes.analyse import analyse_batch, make_batches
from scout.nodes.gather import broaden, collect, run_tools, search_agent
from scout.nodes.memory import load_preferences, save_preferences
from scout.nodes.report import compute_stats, write_brief
from scout.nodes.skills import check_skills
from scout.nodes.understand import (
    ask_user,
    check_request,
    merge_answers,
    plan_search,
    review_plan,
)
from scout.search_log import current_round, relevant_postings, search_results, titles_left
from scout.state import ScoutState

MIN_POSTINGS = 30
MAX_RETRIES = 2
SPARE_CALLS = 2  # room for a repeated or failed search in each round


def is_request_clear(state: ScoutState) -> Literal["ask_user", "plan_search"]:
    return "ask_user" if state["questions"] else "plan_search"


def needs_plan_review(
    state: ScoutState, runtime: Runtime[ScoutContext]
) -> Literal["review_plan", "search_agent"]:
    return "review_plan" if runtime.context.review_plan else "search_agent"


def did_model_call_a_tool(state: ScoutState) -> Literal["run_tools", "collect"]:
    return "run_tools" if state["messages"][-1].tool_calls else "collect"


def keep_searching(state: ScoutState) -> Literal["search_agent", "collect"]:
    """Go back to the model until the target is met or every title in the plan was searched."""
    messages, plan = state["messages"], state["plan"]
    this_round = search_results(current_round(messages))
    out_of_calls = len(this_round) >= len(plan.titles) + SPARE_CALLS
    if out_of_calls or not titles_left(this_round, plan):
        return "collect"
    found = len(relevant_postings(search_results(messages), plan))
    return "collect" if found >= plan.target_postings else "search_agent"


def enough_postings(state: ScoutState) -> Literal["broaden", "stop", "check_skills"] | list[Send]:
    """Widen the search, give up, or start one analysis branch per batch of postings."""
    results = search_results(state["messages"])
    if not any(not r.error or r.postings for r in results):
        return "stop"  # every search failed, so there is no market to describe
    if len(state["postings"]) < MIN_POSTINGS and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    role = state["request"].role
    batches = make_batches(state["postings"])
    # With no postings there is nothing to read, but the brief still has to say so
    return [
        Send("analyse_batch", {"role": role, "postings": batch}) for batch in batches
    ] or "check_skills"


def memory_saver() -> MemorySaver:
    """A checkpointer that may only rebuild our own models when it loads a saved run."""
    allowed = [
        (schemas.__name__, name)
        for name, item in vars(schemas).items()
        if inspect.isclass(item) and issubclass(item, BaseModel) and item is not BaseModel
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def open_store(path: str | Path = ".cache/memory.sqlite") -> SqliteStore:
    """A store on disk, so preferences survive a restart."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
    store.setup()
    return store


def build_graph(checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None):
    graph = StateGraph(ScoutState, context_schema=ScoutContext)

    graph.add_node("load_preferences", load_preferences)
    graph.add_node("check_request", check_request)
    graph.add_node("ask_user", ask_user)
    graph.add_node("merge_answers", merge_answers)
    graph.add_node("plan_search", plan_search)
    graph.add_node("review_plan", review_plan)
    graph.add_node("search_agent", search_agent)
    graph.add_node("run_tools", run_tools)
    graph.add_node("collect", collect)
    graph.add_node("broaden", broaden)
    graph.add_node("analyse_batch", analyse_batch)
    graph.add_node("check_skills", check_skills)
    graph.add_node("compute_stats", compute_stats)
    graph.add_node("write_brief", write_brief)
    graph.add_node("save_preferences", save_preferences)

    graph.add_edge(START, "load_preferences")
    graph.add_edge("load_preferences", "check_request")
    graph.add_conditional_edges("check_request", is_request_clear)
    graph.add_edge("ask_user", "merge_answers")
    graph.add_edge("merge_answers", "plan_search")
    graph.add_conditional_edges("plan_search", needs_plan_review)
    graph.add_edge("review_plan", "search_agent")
    graph.add_conditional_edges("search_agent", did_model_call_a_tool)
    graph.add_conditional_edges("run_tools", keep_searching)
    graph.add_conditional_edges(
        "collect",
        enough_postings,
        {
            "broaden": "broaden",
            "analyse_batch": "analyse_batch",
            "check_skills": "check_skills",
            "stop": END,
        },
    )
    graph.add_edge("broaden", "search_agent")
    graph.add_edge("analyse_batch", "check_skills")  # runs once, after the last batch
    graph.add_edge("check_skills", "compute_stats")
    graph.add_edge("compute_stats", "write_brief")
    graph.add_edge("write_brief", "save_preferences")
    graph.add_edge("save_preferences", END)

    return graph.compile(checkpointer=checkpointer or memory_saver(), store=store)
