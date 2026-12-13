"""Turns a brief into Markdown."""

from scout.schemas import Insight, MarketBrief, SalaryBand, SourcePosting
from scout.text import tidy

DIMENSIONS = {"demand": "Demand", "compensation": "Compensation", "skills": "Skills"}
EXAMPLES = 3


def to_markdown(brief: MarketBrief) -> str:
    request, notes = brief.request, brief.run_notes
    place = request.location or request.country.upper()
    sources = {s.id: s for s in brief.sources}
    lines = [
        f"# Talent market brief: {request.role}, {place}",
        "",
        f'Request: "{brief.original_request}". '
        f"Created on {brief.generated_at:%d %B %Y} from {notes.postings_relevant} live job ads.",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Insights",
    ]
    for dimension, heading in DIMENSIONS.items():
        group = [i for i in brief.insights if i.dimension == dimension]
        if group:
            lines += ["", f"### {heading}", ""]
            lines += [line for insight in group for line in _insight(insight, sources)]

    advice = brief.recommendations
    lines += [
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {advice.job_title}",
        f"- **Salary band:** {_band(advice.salary_band)} {advice.salary_note}".rstrip(),
        f"- **Skills to lead with:** {', '.join(advice.lead_skills) or 'not enough evidence'}",
        "",
        "## Hiring outlook",
        "",
        f"**{brief.hiring_outlook.label}.** {brief.hiring_outlook.reason}",
        "",
        "## Run notes",
        "",
        "**Questions asked**",
        "",
    ]
    lines += [f"- {qa.question} Answer: {qa.answer}" for qa in notes.questions_and_answers] or [
        "- None. The request was clear."
    ]
    lines += [
        "",
        "**Postings**",
        "",
        f"- {notes.postings_fetched} different ads fetched, {notes.postings_analysed} analysed "
        f"after removing duplicates and other roles, {notes.postings_relevant} used",
        "- Search widened "
        + ("once" if notes.times_broadened == 1 else f"{notes.times_broadened} times"),
    ]
    for heading, items in (
        ("Assumptions", notes.assumptions),
        ("Problems during the run", notes.warnings),
        ("Searches", notes.searches),
    ):
        if items:
            lines += ["", f"**{heading}**", "", *(f"- {item}" for item in items)]
    lines += ["", "Job data from [The Adzuna API](https://www.adzuna.com).", ""]
    return "\n".join(lines)


def _insight(insight: Insight, sources: dict[str, SourcePosting]) -> list[str]:
    ads = "1 posting" if insight.postings_count == 1 else f"{insight.postings_count} postings"
    lines = [
        f"- **{insight.confidence} confidence, {ads}.** {insight.finding}",
        f"  - Why this tag: {insight.confidence_reason}",
    ]
    found = [sources[id] for id in insight.posting_ids if id in sources and sources[id].url]
    if found:
        links = ", ".join(f"[{_plain(s.company or s.title)}]({s.url})" for s in found[:EXAMPLES])
        lines.append(f"  - Example ads: {links}")
    return lines


def _plain(text: str) -> str:
    return tidy(text).replace("[", "(").replace("]", ")")


def _band(band: SalaryBand | None) -> str:
    if band is None:
        return "No band."
    return f"{band.currency} {band.low:,.0f} to {band.high:,.0f} a year, median {band.median:,.0f}."
