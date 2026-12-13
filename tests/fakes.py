"""Stand ins for Groq and Adzuna, so the graph can be tested offline."""

from langchain_core.messages import AIMessage

from scout.adzuna import SearchPage
from scout.schemas import (
    AnswerMerge,
    ClarifyingQuestion,
    HiringRequest,
    Posting,
    RequestCheck,
    SearchPlan,
)

REQUEST = HiringRequest(
    role="Data Analyst",
    location="Bangalore",
    country="in",
    seniority=None,
    work_mode="any",
    currency=None,
)
PLAN = SearchPlan(
    titles=["Data Analyst"],
    location="Bangalore",
    country="in",
    max_days_old=30,
    target_postings=100,
    broader_titles=["Business Analyst"],
    broader_location="Karnataka",
)
QUESTIONS = [
    ClarifyingQuestion(field="role", question="Which kind?", options=["Software", "Civil"]),
    ClarifyingQuestion(field="location", question="Where?", options=["All of Texas", "Austin"]),
]


def make_postings(count, title="Data Analyst", start=0, **kwargs):
    return [
        Posting(
            id=f"{title}-{i}",
            title=title,
            company=f"Company {i}",
            location="Bangalore",
            description="SQL and Python",
            currency="INR",
            **kwargs,
        )
        for i in range(start, start + count)
    ]


class FakeLLM:
    """Answers by schema. Searches one new title per call, like a sensible model would."""

    def __init__(self, questions=(), replies=None, plan=PLAN):
        self.replies = {
            RequestCheck: RequestCheck(
                request=REQUEST, is_clear=not questions, questions=list(questions)
            ),
            AnswerMerge: AnswerMerge(request=REQUEST, assumptions=[]),
            SearchPlan: plan,
            **(replies or {}),
        }
        self.calls = []
        self.tool_rounds = 0

    def structured(self, schema, system, user, **kwargs):
        self.calls.append((schema, user))
        reply = self.replies[schema]
        return reply(user) if callable(reply) and not isinstance(reply, type) else reply

    def call_tools(self, messages, tools, *, force):
        self.tool_rounds += 1
        plan = [m for m in messages if m.type == "human"][-1].content
        titles = plan.split("Titles: ")[1].split("\n")[0].split(", ")
        place = plan.split("Location: ")[1].split("\n")[0]
        since = [i for i, m in enumerate(messages) if m.type == "human"][-1]
        done = sum(m.type == "tool" for m in messages[since:])
        if done >= len(titles):
            return AIMessage("Done")
        days = int(plan.split("last ")[1].split(" days")[0])
        args = {
            "title": titles[done],
            "location": "" if place == "whole country" else place,
            "country": "in",
            "max_days_old": days,
            "max_results": 250,
        }
        call = {"name": "search_jobs", "args": args, "id": f"call-{self.tool_rounds}"}
        return AIMessage("", tool_calls=[call])


class FakeJobs:
    """Returns postings from a function of (title, location), or raises what it returns."""

    def __init__(self, find):
        self.find = find
        self.searches = []

    def search(self, title, where, country, max_days_old, page=1):
        self.searches.append((title, where, page))
        found = self.find(title, where)
        if isinstance(found, Exception):
            raise found
        return SearchPage(total=len(found), postings=found[(page - 1) * 50 : page * 50])
