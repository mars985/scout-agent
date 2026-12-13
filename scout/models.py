"""Data models shared by the graph, the jobs tool and the LLM."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Countries the Adzuna API supports, by the code it uses in its URLs.
AdzunaCountry = Literal[
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
]


# --- Intake and clarification ---------------------------------------------


class HiringRequest(BaseModel):
    """What the user wants to hire for, as understood so far."""

    role: str = Field(description="The job role, e.g. 'Data Analyst' or 'Civil Engineer'.")
    location: str = Field(description="The city, region or country, as specific as the user made it.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead"] | None = Field(
        default=None, description="Seniority level, only if the user stated it."
    )
    work_mode: Literal["remote", "hybrid", "onsite"] | None = Field(
        default=None, description="Remote, hybrid or on-site, only if the user stated it."
    )
    currency: str | None = Field(
        default=None, description="ISO 4217 currency code for pay, e.g. 'INR', only if the user stated it."
    )


class IntakeResult(BaseModel):
    """The LLM's reading of a hiring request: the parsed fields, and whether to ask the user anything."""

    request: HiringRequest
    is_clear: bool = Field(
        description="True if the role and location are specific enough to search job postings for."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short questions that would remove the ambiguity. Empty if is_clear is true.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything you assumed instead of asking, e.g. 'Texas means the whole state'.",
    )

    @field_validator("questions")
    @classmethod
    def keep_at_most_three(cls, questions: list[str]) -> list[str]:
        cleaned = [q.strip() for q in questions if q.strip()]
        return cleaned[:3]


class Clarification(BaseModel):
    """One question the agent asked and the user's answer, kept for the run notes."""

    question: str
    answer: str


# --- Search plan ------------------------------------------------------------


class SearchPlan(BaseModel):
    """How the agent will search for postings. The user can approve or edit it."""

    title_variants: list[str] = Field(
        min_length=1,
        description="1-5 job titles employers use for this role, e.g. ['Data Analyst', 'BI Analyst'].",
    )
    country: AdzunaCountry = Field(description="Adzuna country code for the location, e.g. 'in' for India.")
    location: str | None = Field(
        default=None, description="City or region inside the country. None searches the whole country."
    )
    distance_km: int = Field(default=25, ge=0, le=200, description="Search radius around the location.")
    max_days_old: int = Field(default=30, ge=1, le=180, description="Only postings newer than this many days.")
    target_postings: int = Field(default=100, ge=10, le=500, description="How many postings to aim for.")
    match_in: Literal["title", "anywhere"] = Field(
        default="title",
        description="'title' matches job titles only. 'anywhere' also matches descriptions. Use 'title'.",
    )


class PlanResult(BaseModel):
    """The planner's answer: a plan, or a reason there can be none."""

    country: str = Field(description="The country the location is in, in English, e.g. 'India'.")
    covered: bool = Field(description="True if Adzuna has job postings for that country.")
    plan: SearchPlan | None = Field(default=None, description="The search plan. Leave empty if covered is false.")


# --- Postings -------------------------------------------------------------


class Posting(BaseModel):
    """One job posting from the Adzuna response."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: datetime
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False  # True when Adzuna estimated the pay instead of the employer stating it
    contract_type: str | None = None  # "permanent" or "contract"
    contract_time: str | None = None  # "full_time" or "part_time"
    url: str

    @property
    def dedupe_key(self) -> tuple[str, str, str]:
        """The same job is often reposted under a new id, so compare what it is, not its id."""
        return (
            self.title.strip().lower(),
            (self.company or "").strip().lower(),
            (self.location or "").strip().lower(),
        )


# --- Analysis -------------------------------------------------------------


class Count(BaseModel):
    """A name and how many postings it appears in."""

    name: str
    postings: int


class DemandStats(BaseModel):
    relevant_postings: int
    posted_last_7_days: int
    posted_last_30_days: int
    newest_days_ago: int | None = None
    oldest_days_ago: int | None = None
    distinct_employers: int
    top_employers: list[Count]
    top_employers_share: float  # share of postings from the top employers, 0-1
    top_titles: list[Count] = Field(default_factory=list)  # the job titles employers use most
    contract_types: dict[str, int]  # "permanent" / "contract" / "unknown"
    contract_times: dict[str, int]  # "full_time" / "part_time" / "unknown"


class PayStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    postings_with_pay: int  # employer-stated pay only, Adzuna estimates excluded
    disclosure_rate: float  # postings_with_pay / relevant postings, 0-1
    estimated_by_adzuna: int  # left out of every figure below
    converted_from_hourly: int
    dropped_unclear: int  # values too low to be annual and too high to be hourly
    median: float | None = None
    p25: float | None = None
    p75: float | None = None


class SkillStats(BaseModel):
    postings_read: int  # postings whose skills the model read successfully
    top_skills: list[Count]


class MarketAnalysis(BaseModel):
    demand: DemandStats
    pay: PayStats
    skills: SkillStats


# --- LLM output for one batch of postings ------------------------------------


class PostingReading(BaseModel):
    ref: int = Field(description="The posting's number from the list, e.g. 3 for [3].")
    relevant: bool = Field(description="True if this posting is for the requested role or a close variant of it.")
    skills: list[str] = Field(
        default_factory=list,
        description="Skills the posting asks for: tools, languages, methods, domain knowledge, certifications.",
    )


class BatchReading(BaseModel):
    postings: list[PostingReading]


# --- Market brief -----------------------------------------------------------

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class InsightDraft(BaseModel):
    """One finding, as the LLM writes it."""

    fact_ids: list[str] = Field(min_length=1, description="The ids of the facts this finding is based on.")
    finding: str = Field(description="One or two sentences. Use only numbers that appear in those facts.")


class BriefDraft(BaseModel):
    """The parts of the brief the LLM writes. Numbers and confidence are added in code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="3-6 findings a client would care about, most useful first.")
    job_title: str = Field(description="The job title to advertise under, taken from the common titles.")
    top_skills: list[str] = Field(description="Up to 5 skills from the facts to lead the job description with.")
    outlook: Outlook
    outlook_reason: str = Field(description="One sentence explaining the outlook, citing the facts.")


class Insight(BaseModel):
    finding: str
    confidence: Confidence
    postings: int  # how many postings the finding rests on
    evidence: list[str]  # the computed facts behind it, word for word


class Recommendations(BaseModel):
    job_title: str
    salary_band: str | None  # middle 50% of stated pay, or None when too few postings state pay
    salary_band_basis: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions: list[Clarification]
    search_plan: SearchPlan
    searches: list[str]
    postings_found: int
    postings_analysed: int
    assumptions: list[str]
    model: str
    generated_at: datetime


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
