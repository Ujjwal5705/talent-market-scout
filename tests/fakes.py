"""Stand ins for Groq and Adzuna, so the graph can be tested offline."""

import re

from langchain_core.messages import AIMessage

from scout.adzuna import SearchPage
from scout.schemas import (
    AnswerMerge,
    BatchExtraction,
    BriefDraft,
    ClarifyingQuestion,
    DraftInsight,
    ExtractedPosting,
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
    remote_only=False,
    broader_titles=["Business Analyst"],
    broader_location="Karnataka",
    skills_to_check=["SQL", "Tableau"],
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
            description=f"Company {i} needs SQL and Python",
            currency="INR",
            **kwargs,
        )
        for i in range(start, start + count)
    ]


def extract(user):
    """Reads every ad the way the prompt asks for."""
    refs = re.findall(r"^\[(\d+)\]", user, re.M)
    return BatchExtraction(
        items=[
            ExtractedPosting(ref=int(r), relevant=True, skills=["SQL", "Python"], pay_text=None)
            for r in refs
        ]
    )


def write(user):
    """Repeats the facts word for word."""
    facts = re.findall(r"^(\w+) \| \w+ \| \w+ \| (.+)$", user, re.M)
    return BriefDraft(
        summary=facts[0][1],
        insights=[DraftInsight(fact_id=id, finding=text) for id, text in facts],
        lead_skills=["sql", "Made Up Skill"],
        outlook_reason="Employers compete for this role.",
    )


class FakeLLM:
    """Answers by schema. Searches one new title per call, like a sensible model would."""

    def __init__(self, questions=(), replies=None, plan=PLAN, max_results=250):
        self.max_results = max_results
        self.replies = {
            RequestCheck: RequestCheck(
                request=REQUEST, is_clear=not questions, questions=list(questions)
            ),
            AnswerMerge: AnswerMerge(request=REQUEST, assumptions=[]),
            SearchPlan: plan,
            BatchExtraction: extract,
            BriefDraft: write,
            **(replies or {}),
        }
        self.calls = []
        self.tool_rounds = 0

    def structured(self, schema, system, user, **kwargs):
        self.calls.append((schema, user))
        reply = self.replies[schema]
        reply = reply(user) if callable(reply) else reply
        if isinstance(reply, Exception):
            raise reply
        return reply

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
            "max_results": self.max_results,
            "remote_only": "Remote only: yes" in plan,
        }
        call = {"name": "search_jobs", "args": args, "id": f"call-{self.tool_rounds}"}
        return AIMessage("", tool_calls=[call])


class FakeJobs:
    """Returns postings from a function of (title, location), or raises what it returns.

    Full text searches go to their own function of the skill. By default half the ads match.
    """

    def __init__(self, find, find_skill=None):
        self.find = find
        self.find_skill = find_skill
        self.searches = []
        self.skills = []

    def search(self, title, where, country, max_days_old, page=1, skill=None, remote_only=False):
        if skill:
            self.skills.append(skill)
            found = self.find_skill(skill) if self.find_skill else self.find(title, where)[::2]
        else:
            self.searches.append((title, where, page))
            found = self.find(title, where)
        if isinstance(found, Exception):
            raise found
        return SearchPage(total=len(found), postings=found[(page - 1) * 50 : page * 50])
