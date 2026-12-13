"""Nodes that turn a raw request into an agreed search plan."""

from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from scout.adzuna import COUNTRY_CURRENCY, country_code
from scout.context import ScoutContext
from scout.matching import key_words
from scout.prompts import CHECK_REQUEST, MERGE_ANSWERS, PLAN_SEARCH
from scout.schemas import (
    AnswerMerge,
    ClarifyingQuestion,
    HiringRequest,
    QuestionAnswer,
    RequestCheck,
    SearchPlan,
)
from scout.state import ScoutState

MAX_QUESTIONS = 3
DEFAULT_TARGET = 100
MAX_TARGET = 400
EDITABLE_PLAN_FIELDS = (
    "titles",
    "location",
    "country",
    "max_days_old",
    "target_postings",
    "remote_only",
)


def check_request(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Read the request and decide what, if anything, has to be asked."""
    check = runtime.context.llm.structured(RequestCheck, CHECK_REQUEST, state["raw_request"])
    questions = [] if check.is_clear else check.questions[:MAX_QUESTIONS]
    if country_code(check.request.country) not in COUNTRY_CURRENCY:
        questions = [*questions[: MAX_QUESTIONS - 1], _country_question(check.request.country)]
    return {"request": check.request, "questions": questions}


def _country_question(country: str) -> ClarifyingQuestion:
    name = f"'{country}'" if country else "that place"
    return ClarifyingQuestion(
        field="location",
        question=f"I have no job data for {name}. Which supported country should I look at?",
        options=["us", "gb", "in", "sg"],
    )


def ask_user(state: ScoutState) -> dict:
    """Pause until the user answers.

    LangGraph runs this node again from the top when the run resumes, so it does nothing
    except pause. The questions were written by the node before and are already saved.
    """
    questions = state["questions"]
    reply = interrupt(
        {
            "type": "clarify",
            "questions": [q.model_dump(include={"question", "options"}) for q in questions],
        }
    )
    given = [reply] if isinstance(reply, str) else list(reply or [])
    given += [""] * (len(questions) - len(given))
    return {
        "answers": [
            QuestionAnswer(question=q.question, answer=str(a).strip() or "No answer")
            for q, a in zip(questions, given, strict=False)
        ]
    }


def merge_answers(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Fold the answers into the request. Vague answers become written down assumptions."""
    answers = "\n".join(f"Q: {a.question}\nA: {a.answer}" for a in state["answers"])
    user = (
        f"Original request: {state['raw_request']}\n"
        f"Current reading: {state['request'].model_dump_json()}\n\n{answers}"
    )
    merged = runtime.context.llm.structured(AnswerMerge, MERGE_ANSWERS, user)
    return {"request": merged.request, "assumptions": merged.assumptions}


def plan_search(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Draft title variants, place, date range and target."""
    plan = runtime.context.llm.structured(
        SearchPlan,
        PLAN_SEARCH.format(target=DEFAULT_TARGET),
        state["request"].model_dump_json(),
    )
    mode = state["request"].work_mode
    notes = []
    if mode in ("hybrid", "onsite"):
        notes = [f"The jobs API cannot filter for {mode} work, so all ads were included."]
    elif mode == "remote":
        notes = ["Remote means the ad mentions remote work. The jobs API has no exact filter."]
    return {"plan": _tidy(plan, state["request"]), "assumptions": notes}


def _tidy(plan: SearchPlan, request: HiringRequest) -> SearchPlan:
    """Keep the plan inside sane limits whatever the model or the user wrote."""
    titles = list(dict.fromkeys(t.strip() for t in plan.titles if t.strip()))
    # "Nurse" instead of "Registered Nurse" would let in dental and veterinary nurses
    titles = [t for t in titles if not key_words(t) < key_words(request.role)]
    # One general word such as "Engineer" would match every kind of engineer
    broader = [
        t for t in plan.broader_titles if len(t.split()) > 1 or len(request.role.split()) == 1
    ]
    return plan.model_copy(
        update={
            "titles": titles[:5] or [request.role],
            "broader_titles": broader,
            "country": country_code(plan.country),
            "max_days_old": min(max(plan.max_days_old, 1), 180),
            "target_postings": min(max(plan.target_postings, 10), MAX_TARGET),
        }
    )


def review_plan(state: ScoutState) -> dict:
    """Second pause. The user sends "approve" or a dict with the fields to change.

    LangGraph does not accept None or an empty dict as a resume value, so approval is a word.
    """
    plan = state["plan"]
    reply = interrupt(
        {"type": "review_plan", "plan": plan.model_dump(include=set(EDITABLE_PLAN_FIELDS))}
    )
    edits = reply if isinstance(reply, dict) else {}
    edits = {k: v for k, v in edits.items() if k in EDITABLE_PLAN_FIELDS}
    if not edits:
        return {}
    try:
        edited = SearchPlan.model_validate({**plan.model_dump(), **edits})
    except ValidationError:
        return {"warnings": ["The plan edits could not be read, so the original plan was used."]}
    changed = ", ".join(sorted(edits))
    return {
        "plan": _tidy(edited, state["request"]),
        "assumptions": [f"The user edited the search plan ({changed})."],
    }
