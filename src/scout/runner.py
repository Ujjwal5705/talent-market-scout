"""Runs the graph up to the next pause or the end. Shared by the CLI and the web app."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scout.context import ScoutContext
from scout.render import to_markdown
from scout.schemas import MarketBrief

PROGRESS = {
    "check_request": "Read the request",
    "ask_user": "Got your answers",
    "merge_answers": "Updated the request",
    "plan_search": "Planned the search",
    "review_plan": "Plan approved",
    "search_agent": "Chose the next search",
    "run_tools": "Searched for postings",
    "collect": "Removed duplicates and other roles",
    "broaden": "Too few postings, widening the search",
    "analyse_batch": "Analysed a batch of postings",
    "check_skills": "Checked skills against the full ads",
    "compute_stats": "Computed the numbers",
    "write_brief": "Wrote the brief",
}


@dataclass
class Outcome:
    """Exactly one of these is set, unless the jobs API failed and there is nothing to show."""

    pause: dict | None = None
    brief: MarketBrief | None = None
    warnings: list[str] | None = None


def advance(
    graph, graph_input: Any, thread_id: str, context: ScoutContext, on_step: Callable[[str], None]
) -> Outcome:
    """Run until the graph pauses for the user or finishes."""
    config = {"configurable": {"thread_id": thread_id}}
    for update in graph.stream(graph_input, config, context=context, stream_mode="updates"):
        for node in update:
            if node in PROGRESS:
                on_step(PROGRESS[node])
    state = graph.get_state(config)
    if state.interrupts:
        return Outcome(pause=state.interrupts[0].value)
    return Outcome(brief=state.values.get("brief"), warnings=state.values.get("warnings") or [])


def save(brief: MarketBrief, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (folder / "brief.md").write_text(to_markdown(brief), encoding="utf-8")
