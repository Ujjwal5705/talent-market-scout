"""Nodes that compute the numbers and write the brief."""

import logging
import re
from datetime import UTC, datetime

from langgraph.runtime import Runtime

from scout.adzuna import COUNTRY_CURRENCY
from scout.context import ScoutContext
from scout.fx import get_rate
from scout.llm import LLMError
from scout.matching import title_matches
from scout.prompts import WRITE_BRIEF
from scout.schemas import (
    BriefDraft,
    Fact,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketStats,
    Posting,
    Recommendations,
    RunNotes,
    SourcePosting,
)
from scout.search_log import main_search, search_results
from scout.skills import skill_key
from scout.state import ScoutState
from scout.stats import TOP_SKILLS, build_stats, pay_notes
from scout.text import tidy, unsupported_numbers

log = logging.getLogger(__name__)

MAX_INSIGHTS = 7
MIN_LEAD_SHARE = 0.1  # a skill in fewer than 1 in 10 ads should not lead a job description


def relevant_only(state: ScoutState) -> list[Posting]:
    """Postings the LLM agreed are about this role."""
    analysed = state.get("analysed") or []
    if not analysed:
        return state["postings"]  # nothing could be read, so the title match has to do
    keep = {a.posting_id for a in analysed if a.relevant}
    return [p for p in state["postings"] if p.id in keep]


def compute_stats(state: ScoutState) -> dict:
    """Turn postings into facts. No LLM here."""
    plan, postings = state["plan"], relevant_only(state)
    analysed = state.get("analysed") or []
    local = COUNTRY_CURRENCY.get(plan.country, "USD")
    asked = _currency_code(state["request"].currency)
    remembered = _currency_code((state.get("preferences") or {}).get("currency"))
    wanted = asked or remembered or local
    currency, rate, note = wanted, 1.0, None
    if wanted != local:
        quote = get_rate(local, wanted)
        if quote:
            rate = quote[0]
            why = "" if asked else f" {wanted} was remembered from an earlier run."
            note = f"Pay was converted from {local} to {wanted} at the rate of {quote[1]}.{why}"
        else:
            currency = local
            note = f"No exchange rate was available for {wanted}, so pay is shown in {local}."
    widened = state.get("retries", 0) > 0
    main = main_search(state["messages"], plan, widened)
    stats = build_stats(
        postings=postings,
        analysed=analysed,
        skills=state.get("skill_counts") or [],
        plan=plan,
        live_ads=main.total_matches if main else 0,
        widened=widened,
        currency=currency,
        rate=rate,
        now=datetime.now(UTC),
    )
    return {"stats": stats, "assumptions": pay_notes(postings, analysed, note)}


def _currency_code(value: str | None) -> str | None:
    return value.upper() if value and re.fullmatch(r"[A-Za-z]{3}", value) else None


def write_brief(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Let the LLM choose and phrase the findings, then check every number it used."""
    stats, request = state["stats"], state["request"]
    warnings = list(state.get("warnings") or [])
    facts = "\n".join(f"{f.id} | {f.dimension} | {f.confidence} | {f.text}" for f in stats.facts)
    user = (
        f"Role: {request.role}\nPlace: {state['plan'].location or state['plan'].country}\n\n"
        f"Facts (id | dimension | confidence | text)\n{facts}\n\n"
        f"Hiring outlook: {stats.outlook}\nSignals: {'. '.join(stats.outlook_signals)}\n\n"
        f"Notes\n" + ("\n".join(state.get("assumptions") or []) or "none")
    )
    draft, problems = None, []
    try:
        for _ in range(2):
            feedback = "\n\nFix these problems: " + " ".join(problems) if problems else ""
            draft = runtime.context.llm.structured(
                BriefDraft, WRITE_BRIEF, user + feedback, expected_output=1_500
            )
            problems = _find_problems(draft, stats, user)
            if not problems:
                break
            log.info("The draft was sent back: %s", " ".join(problems))
    except LLMError as error:
        if draft is None:
            warnings.append(f"The wording is automatic because the model was unavailable. {error}")
    brief = _assemble(state, draft, user, warnings)
    return {"brief": brief, "warnings": warnings[len(state.get("warnings") or []) :]}


def _find_problems(draft: BriefDraft, stats: MarketStats, source: str) -> list[str]:
    """Reasons to send a draft back to the model."""
    facts = {f.id: f for f in stats.facts}
    problems = []
    for insight in draft.insights:
        fact = facts.get(insight.fact_id)
        if fact is None:
            problems.append(f"'{insight.fact_id}' is not a fact id.")
        elif extra := unsupported_numbers(tidy(insight.finding), fact.text):
            problems.append(f"{fact.id} uses {', '.join(sorted(extra))}, which the fact does not.")
    for name in ("summary", "outlook_reason"):
        if extra := unsupported_numbers(tidy(getattr(draft, name)), source):
            problems.append(f"{name} uses {', '.join(sorted(extra))}, which the facts do not.")
    return problems


def _assemble(
    state: ScoutState, draft: BriefDraft | None, source: str, warnings: list[str]
) -> MarketBrief:
    """Join the model's wording with our numbers. Any sentence that still fails is replaced."""
    stats, request, plan = state["stats"], state["request"], state["plan"]
    facts = {f.id: f for f in stats.facts}

    def checked(text: str | None, fallback: str, allowed: str) -> str:
        text = tidy(text or "")
        return text if text and not unsupported_numbers(text, allowed) else tidy(fallback)

    insights: dict[str, Insight] = {}
    for item in draft.insights if draft else []:
        if (fact := facts.get(item.fact_id)) and item.fact_id not in insights:
            insights[fact.id] = _insight(fact, checked(item.finding, fact.text, fact.text))
    # Every dimension has to be covered, even when the model skipped one
    for fact in stats.facts:
        covered = {i.dimension for i in insights.values()}
        if fact.dimension not in covered or (draft is None and len(insights) < MAX_INSIGHTS):
            insights[fact.id] = _insight(fact, tidy(fact.text))

    worth_leading = [s for s in stats.skills if s.count >= MIN_LEAD_SHARE * s.out_of]
    known = {skill_key(s.name): s.name for s in worth_leading[:TOP_SKILLS]}
    picked = [
        known[k] for s in (draft.lead_skills if draft else []) if (k := skill_key(s)) in known
    ]
    lead = list(dict.fromkeys(picked)) or list(known.values())

    headline = " ".join(facts[id].text for id in ("volume", "pay") if id in facts)
    results = search_results(state["messages"])
    analysed = state.get("analysed") or []
    used = list(insights.values())[:MAX_INSIGHTS]
    return MarketBrief(
        original_request=state["raw_request"],
        request=request,
        summary=checked(draft and draft.summary, headline, source),
        insights=used,
        recommendations=Recommendations(
            job_title=_most_used_title(plan.titles, relevant_only(state)),
            salary_band=stats.salary_band,
            salary_note=stats.salary_note,
            lead_skills=lead,
        ),
        hiring_outlook=HiringOutlook(
            label=stats.outlook,
            reason=checked(
                draft and draft.outlook_reason, ", and ".join(stats.outlook_signals) + ".", source
            ),
        ),
        run_notes=RunNotes(
            questions_and_answers=state.get("answers") or [],
            postings_fetched=len({p.id for r in results for p in r.postings}),
            postings_analysed=len(analysed),
            postings_relevant=stats.relevant_count,
            searches=[
                f"{r.query}: {_live_ads(r.total_matches)}" for r in results if not r.repeated
            ],
            times_broadened=state.get("retries", 0),
            assumptions=[tidy(a) for a in state.get("assumptions") or []],
            warnings=[tidy(w) for w in warnings],
        ),
        generated_at=datetime.now(UTC),
        sources=_sources(state, used),
    )


def _insight(fact: Fact, finding: str) -> Insight:
    return Insight(
        dimension=fact.dimension,
        finding=finding,
        confidence=fact.confidence,
        confidence_reason=fact.confidence_reason,
        postings_count=fact.postings_count,
        posting_ids=fact.posting_ids,
    )


def _sources(state: ScoutState, insights: list[Insight]) -> list[SourcePosting]:
    """Every ad an insight points at, so each number can be checked by hand."""
    wanted = {id for insight in insights for id in insight.posting_ids}
    found = {p.id: p for p in [*state["postings"], *(state.get("skill_postings") or [])]}
    return [
        SourcePosting(
            id=p.id,
            title=p.title,
            company=p.company,
            location=p.location,
            posted=p.created,
            url=p.url,
        )
        for id, p in found.items()
        if id in wanted
    ]


def _most_used_title(titles: list[str], postings: list[Posting]) -> str:
    """The planned title that most ads use. On a tie the first one, as it is closest to the role."""
    return max(titles, key=lambda title: sum(title_matches(p.title, [title]) for p in postings))


def _live_ads(count: int) -> str:
    return "1 live ad" if count == 1 else f"{count} live ads"
