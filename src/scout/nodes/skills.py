"""Node that checks skills against the full text of the ads."""

from concurrent.futures import ThreadPoolExecutor

from langgraph.runtime import Runtime

from scout.adzuna import PAGE_SIZE, JobsApiError
from scout.context import ScoutContext
from scout.schemas import Posting, SkillCount
from scout.search_log import SearchResult, current_round, search_results
from scout.skills import count_skills, display_name, is_specific, search_names, skill_key
from scout.state import ScoutState

SKILLS_TO_CHECK = 10
MIN_MENTIONS = 2
PARALLEL_SEARCHES = 4


def check_skills(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Count how many live ads mention each skill anywhere in their text.

    Adzuna returns only the first 500 characters of an ad, which is often about the company. Its
    search does cover the whole ad, so one search per skill gives the real count.
    """
    analysed = [a for a in state.get("analysed") or [] if a.relevant]
    seen = count_skills(analysed)
    searches = [r for r in search_results(current_round(state["messages"])) if r.total_matches]
    if not searches:
        return {"skill_counts": []}
    main = max(searches, key=lambda r: r.total_matches)

    candidates = _candidates(seen, state["plan"].skills_to_check, state["request"].role)
    counts, postings, errors = [], [], set()
    with ThreadPoolExecutor(max_workers=PARALLEL_SEARCHES) as pool:
        results = list(pool.map(lambda s: _count(s, main, runtime.context.jobs), candidates))
    for skill, result in zip(candidates, results, strict=True):
        if isinstance(result, JobsApiError):
            errors.add(str(result))
            continue
        count, found = result
        if count >= min(MIN_MENTIONS, main.total_matches):
            counts.append(
                SkillCount(
                    name=skill,
                    count=count,
                    out_of=main.total_matches,
                    posting_ids=[p.id for p in found],
                    source="full text",
                )
            )
            postings += found
    warnings = [f"Some skills could not be checked. {e}" for e in sorted(errors)]
    if not counts:
        counts = [
            SkillCount(
                name=name, count=len(ids), out_of=len(analysed), posting_ids=ids, source="snippet"
            )
            for name, ids in seen
            if is_specific(name, state["request"].role)
        ]
    counts.sort(key=lambda s: -s.count)
    return {"skill_counts": counts, "skill_postings": postings, "warnings": warnings}


def _candidates(seen: list[tuple[str, list[str]]], suggested: list[str], role: str) -> list[str]:
    """Skills that several extracts mention, then the ones suggested in the plan."""
    from_ads = [name for name, ids in seen if len(ids) >= MIN_MENTIONS and is_specific(name, role)]
    names = [*from_ads[: SKILLS_TO_CHECK // 2], *(s for s in suggested if is_specific(s, role))]
    unique = {skill_key(name): display_name(name) for name in names}
    return list(unique.values())[:SKILLS_TO_CHECK]


def _count(skill: str, main: SearchResult, jobs) -> tuple[int, list[Posting]] | JobsApiError:
    """Ads that mention the skill under any of its names, each ad counted once."""
    try:
        return _count_names(skill, main, jobs)
    except JobsApiError as error:
        return error


def _count_names(skill: str, main: SearchResult, jobs) -> tuple[int, list[Posting]]:
    pages = [
        jobs.search(
            main.title,
            main.location,
            main.country,
            main.max_days_old,
            skill=name,
            remote_only=main.remote_only,
        )
        for name in search_names(skill)
    ]
    found = {p.id: p for page in pages for p in page.postings}
    if all(page.total <= PAGE_SIZE for page in pages):
        return len(found), list(found.values())
    # Too many to list, so overlaps are unknown. The largest single count is a safe minimum
    return max(page.total for page in pages), list(found.values())
