"""Web version of the agent. Start it with: uv run streamlit run app.py"""

import hmac
import os
import uuid
from dataclasses import replace

import streamlit as st
from langgraph.types import Command

from scout.adzuna import COUNTRY_CURRENCY
from scout.config import MissingKeys, load_context
from scout.graph import build_graph, open_store
from scout.llm import LLMError
from scout.render import to_markdown
from scout.runner import advance

EXAMPLES = ("Data Analyst, Bangalore", "Engineer, Texas", "Registered Nurse, Leeds")


@st.cache_resource
def shared():
    """One graph and one set of clients for everyone, so all runs share the same rate limits."""
    return build_graph(store=open_store()), load_context()


def start_run(request: str, user: str, review_plan: bool) -> None:
    st.session_state.run = {
        "thread": str(uuid.uuid4()),
        "request": request,
        "user": user,
        "review_plan": review_plan,
        "input": {"raw_request": request},  # what the graph gets next
        "busy": True,  # the graph has work to do
        "steps": [],
        "outcome": None,
        "error": None,
    }


def resume(answer) -> None:
    """Hand the user's answer to the paused run. The same thread carries on."""
    st.session_state.run.update(input=Command(resume=answer), busy=True, outcome=None)


def work(run: dict) -> None:
    """Run the graph until it needs the user again, finishes or fails."""
    graph, clients = shared()
    context = replace(clients, user_id=run["user"], review_plan=run["review_plan"])
    with st.status("Working on it. A full run takes one to two minutes.", expanded=True):
        for step in run["steps"]:
            st.write(step)

        def show(step: str) -> None:
            run["steps"].append(step)
            st.write(step)

        try:
            run["outcome"] = advance(graph, run["input"], run["thread"], context, show)
        except LLMError as error:
            run["error"] = str(error)
            run["input"] = None  # makes LangGraph carry on from the last saved step
    run["busy"] = False


def passcode_ok() -> bool:
    expected = os.getenv("APP_PASSCODE", "")
    if not expected or st.session_state.get("unlocked"):
        return True
    given = st.text_input("Passcode", type="password")
    if given and hmac.compare_digest(given.encode(), expected.encode()):
        st.session_state.unlocked = True
        st.rerun()
    if given:
        st.error("That passcode is not right.")
    return False


def request_form() -> None:
    with st.form("request"):
        text = st.text_input("Role and location", placeholder=EXAMPLES[0])
        first, second, third = st.columns(3)
        seniority = first.selectbox("Seniority", ["Any", "Junior", "Mid level", "Senior", "Lead"])
        mode = second.selectbox("Work mode", ["Any", "Remote", "Hybrid", "Onsite"])
        currencies = ["Automatic", *sorted(set(COUNTRY_CURRENCY.values()))]
        currency = third.selectbox("Currency", currencies)
        user = st.text_input(
            "Your name (optional)", help="Used to remember your currency for the next run."
        )
        review = st.checkbox("Let me approve the search plan first")
        if st.form_submit_button("Write the brief", type="primary"):
            if not text.strip():
                st.warning("Please enter a role and a location.")
                return
            extras = [
                f"{name}: {value}"
                for name, value, default in (
                    ("Seniority", seniority, "Any"),
                    ("Work mode", mode, "Any"),
                    ("Currency", currency, "Automatic"),
                )
                if value != default
            ]
            start_run(". ".join([text.strip(), *extras]), user.strip().lower(), review)
            st.rerun()
    st.caption("Try: " + "  |  ".join(EXAMPLES))


def question_form(pause: dict) -> None:
    st.subheader("I need to know a bit more")
    with st.form("questions"):
        answers = []
        for number, question in enumerate(pause["questions"]):
            # Nothing is selected at first, so a quick click cannot pick an answer by accident
            choice = st.radio(
                question["question"], question["options"], index=None, key=f"choice-{number}"
            )
            own = st.text_input("Or in your own words", key=f"own-{number}")
            answers.append(own.strip() or choice or "")
        st.caption("Leave a question empty and I will pick the most common option and say so.")
        if st.form_submit_button("Continue", type="primary"):
            resume(answers)
            st.rerun()


def plan_form(plan: dict) -> None:
    st.subheader("Is this search plan right?")
    with st.form("plan"):
        edited = {
            "titles": st.text_area(
                "Job titles, one per line", "\n".join(plan["titles"])
            ).splitlines(),
            "location": st.text_input("Location (empty for the whole country)", plan["location"]),
            "country": st.selectbox(
                "Country",
                sorted(COUNTRY_CURRENCY),
                index=sorted(COUNTRY_CURRENCY).index(plan["country"])
                if plan["country"] in COUNTRY_CURRENCY
                else 0,
            ),
            "max_days_old": st.slider("Posted in the last days", 1, 180, plan["max_days_old"]),
            "target_postings": st.slider("Postings to aim for", 10, 400, plan["target_postings"]),
            "remote_only": st.checkbox("Only ads that mention remote work", plan["remote_only"]),
        }
        if st.form_submit_button("Start the search", type="primary"):
            changes = {field: value for field, value in edited.items() if value != plan[field]}
            resume(changes or "approve")
            st.rerun()


def show_brief(brief) -> None:
    markdown = to_markdown(brief)
    text_tab, ads_tab, json_tab = st.tabs(["Brief", "Ads behind the numbers", "JSON"])
    with text_tab:
        st.markdown(markdown.replace("$", "\\$"))
        left, right = st.columns(2)
        left.download_button("Download Markdown", markdown, "brief.md")
        right.download_button("Download JSON", brief.model_dump_json(indent=2), "brief.json")
    with ads_tab:
        st.dataframe(
            [s.model_dump(exclude={"id"}) for s in brief.sources],
            column_config={
                "url": st.column_config.LinkColumn("link", display_text="open"),
                "posted": st.column_config.DateColumn(),
            },
            hide_index=True,
        )
    with json_tab:
        st.json(brief.model_dump_json())


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", page_icon=":material/search:")
    st.title("Talent Market Scout")
    st.write("Turns a hiring request into a market brief based on live job ads.")
    if not passcode_ok():
        return
    run = st.session_state.get("run")
    if run is None:
        request_form()
        return

    st.info(run["request"])
    if st.button("Start over"):
        del st.session_state.run
        st.rerun()
    if run["busy"]:
        try:
            work(run)
        except MissingKeys as error:
            st.error(str(error))
            return
        st.rerun()
    show_result(run)


def show_result(run: dict) -> None:
    outcome = run["outcome"]
    if run["error"]:
        st.error(run["error"])
        if st.button("Continue from the last step"):
            run.update(error=None, busy=True)
            st.rerun()
    elif outcome.pause and outcome.pause["type"] == "clarify":
        question_form(outcome.pause)
    elif outcome.pause:
        plan_form(outcome.pause["plan"])
    elif outcome.brief:
        show_brief(outcome.brief)
    else:
        st.error("No brief could be written. " + " ".join(outcome.warnings or []))


main()
