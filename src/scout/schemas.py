"""Pydantic models used across the graph.

There are two kinds of model in this file.

1. Models the LLM fills in (RequestCheck, AnswerMerge, SearchPlan, BatchExtraction, BriefDraft).
   Groq strict mode needs every field to be required, so these have no defaults and
   use ``X | None`` when a value can be missing.
2. Models our own code builds (Posting, Fact, MarketStats, MarketBrief). The LLM never
   writes these directly, which is how we keep the numbers honest.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Dimension = Literal["demand", "compensation", "skills"]


class LLMModel(BaseModel):
    """Base for anything the LLM returns. Extra keys are rejected so bad output fails early."""

    model_config = ConfigDict(extra="forbid")


# Filled in by the LLM


class HiringRequest(LLMModel):
    role: str = Field(description="Job role in plain words, for example 'Data Analyst'")
    location: str = Field(description="City, state or region. Empty string for a whole country")
    country: str = Field(description="Two letter ISO country code in lower case, for example 'in'")
    seniority: str | None = Field(description="Seniority if the user gave one, otherwise null")
    work_mode: WorkMode = Field(description="'any' unless the user said otherwise")
    currency: str | None = Field(description="ISO currency code if the user asked for one")


class ClarifyingQuestion(LLMModel):
    field: Literal["role", "location", "seniority", "work_mode", "currency"]
    question: str = Field(description="One short question the user can answer in a few words")
    options: list[str] = Field(description="Two to four likely answers")


class RequestCheck(LLMModel):
    """What the agent understood from the raw request, and what is still unclear."""

    request: HiringRequest
    is_clear: bool = Field(description="True when a search can start without guessing")
    questions: list[ClarifyingQuestion] = Field(description="Empty when is_clear is true, max 3")


class AnswerMerge(LLMModel):
    """The request after the user's answers have been folded in."""

    request: HiringRequest
    assumptions: list[str] = Field(
        description="One sentence for every point that was still vague and had to be assumed"
    )


class SearchPlan(LLMModel):
    titles: list[str] = Field(description="Two to four job titles that mean the same role")
    location: str = Field(description="Location text for the jobs API, empty for whole country")
    country: str = Field(description="Two letter ISO country code in lower case")
    max_days_old: int = Field(description="Only postings from the last N days")
    target_postings: int = Field(description="How many postings to aim for")
    remote_only: bool = Field(description="True only when the request asks for remote work")
    broader_titles: list[str] = Field(description="Wider titles to try if too few postings")
    broader_location: str = Field(description="Wider area to try, empty for whole country")
    skills_to_check: list[str] = Field(description="Skills to look for in the full ad text")


class ExtractedPosting(LLMModel):
    ref: int = Field(description="The number shown next to the posting")
    relevant: bool = Field(description="False when the posting is for a different job")
    skills: list[str] = Field(description="Skills, tools or certifications named in the text")
    pay_text: str | None = Field(description="Pay exactly as written in the text, or null")


class BatchExtraction(LLMModel):
    items: list[ExtractedPosting]


class DraftInsight(LLMModel):
    fact_id: str = Field(description="Id of the fact this insight is based on")
    finding: str = Field(description="One plain sentence for a client")


class BriefDraft(LLMModel):
    """The wording of the brief. Counts, confidence and pay bands are added by code."""

    summary: str = Field(description="Two to three sentences on this market")
    insights: list[DraftInsight]
    job_title: str = Field(description="Suggested title for the job ad")
    lead_skills: list[str] = Field(description="Three to six skills taken from the skills facts")
    outlook_reason: str = Field(description="One line that explains the given hiring outlook")


# Built by our own code


class Posting(BaseModel):
    """One job ad after it has been cleaned up from the API response."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: datetime | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    currency: str


class AnnualPay(BaseModel):
    """Pay for one posting, always yearly and always in the currency of the brief."""

    posting_id: str
    low: float
    high: float
    source: Literal["api", "text"]
    original_period: Literal["year", "month", "week", "day", "hour"]

    @property
    def midpoint(self) -> float:
        return (self.low + self.high) / 2


class AnalysedPosting(BaseModel):
    """What one batch learned about one posting."""

    posting_id: str
    relevant: bool
    skills: list[str] = []
    pay_text: str | None = None


class SkillCount(BaseModel):
    """How many ads ask for one skill."""

    name: str
    count: int
    out_of: int  # how many ads were checked
    posting_ids: list[str]  # at most one page of ids when the count comes from a search
    source: Literal["full text", "snippet"]


class Fact(BaseModel):
    """A computed statement with the postings behind it. Insights can only point at facts."""

    id: str
    dimension: Dimension
    text: str
    postings_count: int  # how many postings the statement was measured on
    posting_ids: list[str]  # the ones that match it, for example the ads that mention SQL
    confidence: Confidence
    confidence_reason: str


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    low: float
    median: float
    high: float
    postings_count: int


class MarketStats(BaseModel):
    relevant_count: int
    facts: list[Fact]
    salary_band: SalaryBand | None
    salary_note: str
    skills: list[SkillCount]
    outlook: Outlook
    outlook_signals: list[str]


class Insight(BaseModel):
    dimension: Dimension
    finding: str
    confidence: Confidence
    confidence_reason: str
    postings_count: int  # how many postings the finding was measured on
    posting_ids: list[str]  # the ones that match it, listed in MarketBrief.sources


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    salary_note: str
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class QuestionAnswer(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QuestionAnswer]
    postings_fetched: int
    postings_analysed: int
    postings_relevant: int  # analysed and confirmed to be about this role
    searches: list[str]
    times_broadened: int
    assumptions: list[str]
    warnings: list[str]


class SourcePosting(BaseModel):
    """Enough to find the original ad again."""

    id: str
    title: str
    company: str | None
    location: str | None
    posted: datetime | None
    url: str | None


class MarketBrief(BaseModel):
    original_request: str  # what the user typed
    request: HiringRequest  # how the agent understood it after any questions
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    generated_at: datetime
    data_source: str = "The Adzuna API, https://www.adzuna.com"
    sources: list[SourcePosting]
