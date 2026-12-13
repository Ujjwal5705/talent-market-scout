"""Command line version of the agent."""

import argparse
import re
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.config import MissingKeys, load_context
from scout.graph import build_graph, open_store
from scout.llm import LLMError
from scout.render import to_markdown
from scout.runner import advance, save


def main() -> None:
    args = _parse_args()
    request = args.request or input("What role are you hiring for, and where? ").strip()
    if not request:
        sys.exit("Please give a role and a location.")
    try:
        context = load_context(review_plan=args.review_plan, user_id=args.user)
        brief, warnings = _run(request, context)
    except (MissingKeys, LLMError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
    if brief is None:
        sys.exit("No brief could be written. " + " ".join(warnings))

    print("\n" + to_markdown(brief))
    folder = Path(args.out) / re.sub(r"[^a-z0-9]+", "-", request.lower()).strip("-")[:60]
    save(brief, folder)
    print(f"Saved to {folder}/brief.json and {folder}/brief.md")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a talent market brief from live job ads.")
    parser.add_argument("request", nargs="?", help='for example "Data Analyst, Bangalore"')
    parser.add_argument(
        "--review-plan", action="store_true", help="pause to approve or edit the search plan"
    )
    parser.add_argument(
        "--user", default="local", help="whose preferences to remember (default: local)"
    )
    parser.add_argument("--out", default="runs", help="folder for the results (default: runs)")
    return parser.parse_args()


def _run(request: str, context):
    graph, thread = build_graph(store=open_store()), str(uuid.uuid4())
    graph_input = {"raw_request": request}
    while True:
        outcome = advance(graph, graph_input, thread, context, lambda step: print(f"  {step}"))
        if outcome.pause is None:
            return outcome.brief, outcome.warnings
        ask = _ask_questions if outcome.pause["type"] == "clarify" else _ask_about_plan
        graph_input = Command(resume=ask(outcome.pause))


def _ask_questions(pause: dict) -> list[str]:
    print("\nBefore I search, I need to know:")
    answers = []
    for question in pause["questions"]:
        print(f"\n{question['question']}")
        options = question["options"]
        for number, option in enumerate(options, start=1):
            print(f"  {number}. {option}")
        reply = input("Number or your own words: ").strip()
        picked = reply.isdigit() and 1 <= int(reply) <= len(options)
        answers.append(options[int(reply) - 1] if picked else reply)
    print()
    return answers


def _ask_about_plan(pause: dict) -> str | dict:
    print("\nThis is the search plan:")
    for field, value in pause["plan"].items():
        print(f"  {field}: {', '.join(value) if isinstance(value, list) else value}")
    print("Press Enter to approve, or type changes such as: location=Pune, max_days_old=60")
    edits = {}
    # Split on commas that are followed by another field, so title lists can contain commas
    for part in re.split(r",\s*(?=\w+\s*=)", input("> ").strip()):
        field, equals, value = part.partition("=")
        if equals:
            value = value.strip()
            names = [v.strip() for v in value.split(",")]
            edits[field.strip()] = names if field.strip() == "titles" else value
    print()
    return edits or "approve"


if __name__ == "__main__":
    main()
