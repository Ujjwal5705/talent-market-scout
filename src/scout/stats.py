"""All the numbers in the brief are computed here, with plain Python and no LLM.

The LLM reads ads and writes sentences. It never counts. That way every number can be traced to a
list of postings, and the same postings always give the same numbers.
"""

from collections import Counter
from datetime import datetime
from statistics import median

from scout.salary import pay_for_posting, summarise
from scout.schemas import (
    AnalysedPosting,
    Confidence,
    Fact,
    MarketStats,
    Outlook,
    Posting,
    SalaryBand,
    SearchPlan,
    SkillCount,
)

# Confidence. At 40 ads a percentage is accurate to about 15 points either way, at 10 ads to
# about 30 points. Below 10 a single ad can change the story.
HIGH_FROM = 40
MEDIUM_FROM = 10
# Pay is mixed when the middle 50% is wider than half of the median
MIXED_PAY_SPREAD = 0.5
MIN_ADS_FOR_PAY_BAND = 3

# Hiring outlook. One point per signal. 0 is Favourable, 1 is Competitive, 2 or more Hard to fill
MANY_EMPLOYERS = 40
MANY_LIVE_ADS = 300
OLD_AD_DAYS = 14
OLD_AD_SHARE = 0.35
ALMOST_NO_ADS = 5

TOP_SKILLS = 6


def confidence(sample: int, widened: bool = False, mixed: bool = False) -> tuple[Confidence, str]:
    """Tag a finding by how many ads it rests on, then drop one level for each weakness."""
    levels: list[Confidence] = ["Low", "Medium", "High"]
    level = 2 if sample >= HIGH_FROM else 1 if sample >= MEDIUM_FROM else 0
    reasons = [f"based on {_ads(sample)}"]
    if widened:
        level -= 1
        reasons.append("the search had to be widened")
    if mixed:
        level -= 1
        reasons.append("pay varies a lot between ads")
    return levels[max(level, 0)], ", ".join(reasons)


def outlook(
    employers: int, live_ads: int, old_share: float, widened: bool, found: int
) -> tuple[Outlook, list[str]]:
    """Apply the fixed rules. Job ads say nothing about supply, so this is a demand side view."""
    signals = []
    if employers >= MANY_EMPLOYERS or live_ads >= MANY_LIVE_ADS:
        signals.append(f"{employers} employers are hiring for this role, with {live_ads} live ads")
    if old_share >= OLD_AD_SHARE:
        signals.append(f"{old_share:.0%} of ads have been open for more than {OLD_AD_DAYS} days")
    if widened:
        signals.append("the search had to be widened because the first one found too few ads")
    if found < ALMOST_NO_ADS:
        signals.append(f"only {found} ads were found, which points to a rare role")
        return "Hard to fill", signals
    if not signals:
        return "Favourable", ["few employers compete and ads do not stay open for long"]
    return ("Competitive" if len(signals) == 1 else "Hard to fill"), signals


def build_stats(
    *,
    postings: list[Posting],
    analysed: list[AnalysedPosting],
    skills: list[SkillCount],
    plan: SearchPlan,
    live_ads: int,
    widened: bool,
    currency: str,
    rate: float,
    now: datetime,
) -> MarketStats:
    """Compute every fact from the postings that are really about the role."""
    count = len(postings)
    live_ads = max(live_ads, count)
    place = plan.location or f"the whole country ({plan.country.upper()})"
    facts: list[Fact] = []

    def add(
        id: str, dimension, text: str, ids: list[str], sample: int | None = None, **weak
    ) -> None:
        sample = count if sample is None else sample
        tag, reason = confidence(sample, widened, **weak)
        facts.append(
            Fact(
                id=id,
                dimension=dimension,
                text=text,
                postings_count=sample,
                posting_ids=ids,
                confidence=tag,
                confidence_reason=reason,
            )
        )

    ids = [p.id for p in postings]
    days = plan.max_days_old
    add(
        "volume",
        "demand",
        f"{count} relevant and unique ads from the last {days} days were analysed for {place}."
        + (f" They are a sample of at least {live_ads} live ads." if live_ads > count else ""),
        ids,
    )

    ages = {p.id: (now - p.created).days for p in postings if p.created}
    if ages:
        fresh = [id for id, age in ages.items() if age <= 7]
        add(
            "recency",
            "demand",
            f"{_share(len(fresh), len(ages))} were posted in the last 7 days. "
            f"The typical ad is {median(ages.values()):.0f} days old.",
            fresh,
        )

    employers = Counter(p.company for p in postings if p.company)
    if employers:
        top = [(name, n) for name, n in employers.most_common(5) if n > 1][:3]
        most = ", ".join(f"{name} ({n} ads)" for name, n in top)
        text = f"{len(employers)} different employers are hiring. " + (
            f"The most active are {most}." if most else "None of them has more than one ad."
        )
        add("employers", "demand", text, [p.id for p in postings if p.company])

    pay_texts = {a.posting_id: a.pay_text for a in analysed}
    pay = [q for p in postings if (q := pay_for_posting(p, pay_texts.get(p.id), rate))]
    band, note = None, "No ad stated a usable salary, so no band is suggested."
    if count:
        add(
            "disclosure",
            "compensation",
            f"{_share(len(pay), count)} state their pay.",
            [q.posting_id for q in pay],
            sample=count,
        )
    if len(pay) >= MIN_ADS_FOR_PAY_BAND:
        low, middle, high = (_round(v) for v in summarise(pay))
        band = SalaryBand(
            currency=currency, low=low, median=middle, high=high, postings_count=len(pay)
        )
        add(
            "pay",
            "compensation",
            f"The median stated pay is {currency} {middle:,.0f} a year. The middle 50% of ads pay "
            f"between {currency} {low:,.0f} and {currency} {high:,.0f}.",
            [q.posting_id for q in pay],
            sample=len(pay),
            mixed=(high - low) / middle > MIXED_PAY_SPREAD,
        )
        note = (
            f"Middle 50% of stated pay. {facts[-1].confidence} confidence, based on {len(pay)} ads."
        )
    elif pay:
        note = f"Only {_ads(len(pay))} stated pay, which is too few to suggest a band."

    for skill in skills[:TOP_SKILLS]:
        where = "live ads" if skill.source == "full text" else "ads, judged by a short extract,"
        add(
            f"skill_{len(facts)}",
            "skills",
            f"{skill.name} is mentioned in {_share(skill.count, skill.out_of, where)}.",
            skill.posting_ids,
            sample=skill.out_of,
        )

    # Only ads from the last 30 days, so a widened date range does not make the market look slow
    recent = [age for age in ages.values() if age <= 30]
    old_share = sum(age > OLD_AD_DAYS for age in recent) / len(recent) if recent else 0.0
    label, signals = outlook(len(employers), live_ads, old_share, widened, count)
    return MarketStats(
        relevant_count=count,
        facts=facts,
        salary_band=band,
        salary_note=note,
        skills=skills,
        outlook=label,
        outlook_signals=signals,
    )


def pay_notes(
    postings: list[Posting], analysed: list[AnalysedPosting], wrong_currency: str | None
) -> list[str]:
    """Plain sentences about what was done to the pay data."""
    pay_texts = {a.posting_id: a.pay_text for a in analysed}
    pay = [q for p in postings if (q := pay_for_posting(p, pay_texts.get(p.id)))]
    notes = []
    converted = sum(q.original_period != "year" for q in pay)
    if converted:
        notes.append(
            f"{_ads(converted)} gave pay that is not yearly. It was converted "
            "using 2,080 hours, 260 days, 52 weeks or 12 months a year."
        )
    estimated = sum(p.salary_is_predicted for p in postings)
    if estimated:
        notes.append(
            f"For {_ads(estimated)} the only salary is an estimate by Adzuna. "
            "The employer did not state it, so it was not used."
        )
    if wrong_currency:
        notes.append(wrong_currency)
    return notes


def _ads(count: int) -> str:
    return "1 ad" if count == 1 else f"{count} ads"


def _share(part: int, whole: int, noun: str = "ads") -> str:
    percent = f"{part / whole:.0%}" if whole else "0%"
    return f"{part} of {whole} {noun} ({percent})"


def _round(value: float) -> float:
    """Round for reading. 119,999 becomes 120,000 and 1,452,310 becomes 1,452,000."""
    return float(round(value, -3 if value >= 1_000_000 else -2))
