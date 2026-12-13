"""Builds the market brief.

Python turns the analysis into facts and sets every confidence tag. The LLM only writes the words
around those facts, and each insight must name the facts it uses, so every number traces back to postings.
"""

from dataclasses import dataclass

from scout.models import (
    BriefDraft,
    Confidence,
    HiringOutlook,
    Insight,
    MarketAnalysis,
    MarketBrief,
    PayStats,
    Recommendations,
    RunNotes,
)

# Confidence thresholds, by how many postings back a fact.
# 30 matches MIN_POSTINGS in the fetch step: below it, medians and rankings move a lot between searches.
HIGH_FROM = 30
MEDIUM_FROM = 10
WIDE_PAY_SPREAD = 0.5  # middle 50% wider than half the median = inconsistent pay
LOW_DISCLOSURE = 0.25  # if few postings state pay, those that do may not be typical
MIN_PAY_FOR_BAND = 3

RANK = {"Low": 0, "Medium": 1, "High": 2}


@dataclass(frozen=True)
class Fact:
    id: str
    statement: str
    postings: int
    confidence: Confidence


def confidence_for(postings: int) -> Confidence:
    if postings >= HIGH_FROM:
        return "High"
    if postings >= MEDIUM_FROM:
        return "Medium"
    return "Low"


def at_most(level: Confidence, cap: Confidence) -> Confidence:
    return level if RANK[level] <= RANK[cap] else cap


def pay_confidence(pay: PayStats) -> Confidence:
    level = confidence_for(pay.postings_with_pay)
    spread = (pay.p75 - pay.p25) / pay.median if pay.median and pay.p25 is not None else 0
    if spread > WIDE_PAY_SPREAD or pay.disclosure_rate < LOW_DISCLOSURE:
        level = at_most(level, "Medium")
    return level


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def build_facts(analysis: MarketAnalysis) -> list[Fact]:
    d, pay, skills = analysis.demand, analysis.pay, analysis.skills
    n = d.relevant_postings
    facts = [
        Fact(
            "volume",
            f"{n} relevant postings: {d.posted_last_7_days} posted in the last 7 days "
            f"and {d.posted_last_30_days} in the last 30.",
            n,
            confidence_for(n),
        ),
    ]

    if d.top_employers:
        names = ", ".join(f"{e.name} ({e.postings})" for e in d.top_employers)
        facts.append(
            Fact(
                "employers",
                f"{d.distinct_employers} different employers are hiring. The top {len(d.top_employers)} "
                f"posted {d.top_employers_share:.0%} of the jobs: {names}.",
                n,
                confidence_for(n),
            )
        )

    if d.top_titles:
        titles = ", ".join(f"{t.name} ({t.postings})" for t in d.top_titles)
        facts.append(Fact("titles", f"Most common job titles: {titles}.", n, confidence_for(n)))

    stated = n - d.contract_types.get("unknown", 0)
    if stated:
        facts.append(
            Fact(
                "contract",
                f"Of {stated} postings that state a contract type, {d.contract_types.get('permanent', 0)} are "
                f"permanent and {d.contract_types.get('contract', 0)} are contract.",
                stated,
                confidence_for(stated),
            )
        )

    facts.append(
        Fact(
            "pay_disclosure",
            f"{pay.postings_with_pay} of {n} postings ({pay.disclosure_rate:.0%}) state pay.",
            n,
            confidence_for(n),
        )
    )
    if pay.median is not None:
        band = (
            f", middle 50% {money(pay.p25, pay.currency)} to {money(pay.p75, pay.currency)}"
            if pay.p25 is not None
            else ""
        )
        facts.append(
            Fact(
                "pay_range",
                f"Median stated pay is {money(pay.median, pay.currency)} a year{band}, "
                f"from {pay.postings_with_pay} postings.",
                pay.postings_with_pay,
                pay_confidence(pay),
            )
        )

    # Skills come from ~500-character snippets, so a skill can be missed even when a posting asks for it.
    # That caps skill facts at Medium however many postings mention them.
    for i, skill in enumerate(skills.top_skills[:5], start=1):
        facts.append(
            Fact(
                f"skill_{i}",
                f"{skill.name} is asked for in {skill.postings} of {skills.postings_read} postings read.",
                skill.postings,
                at_most(confidence_for(skill.postings), "Medium"),
            )
        )
    return facts


def describe_facts(facts: list[Fact]) -> str:
    return "\n".join(f"[{f.id}] {f.statement}" for f in facts)


def assemble(
    draft: BriefDraft,
    facts: list[Fact],
    analysis: MarketAnalysis,
    role: str,
    location: str,
    run_notes: RunNotes,
) -> MarketBrief:
    by_id = {f.id: f for f in facts}

    insights = []
    for d in draft.insights:
        used = [by_id[i] for i in d.fact_ids if i in by_id]
        if not used:  # the model cited no real fact, so we cannot trace the finding: drop it
            run_notes.assumptions.append(f"Dropped an insight that cited no known fact: {d.finding}")
            continue
        insights.append(
            Insight(
                finding=d.finding,
                confidence=min((f.confidence for f in used), key=RANK.get),  # as strong as its weakest fact
                postings=min(f.postings for f in used),
                evidence=[f.statement for f in used],
            )
        )

    pay = analysis.pay
    if pay.p25 is not None and pay.postings_with_pay >= MIN_PAY_FOR_BAND:
        band = f"{money(pay.p25, pay.currency)} to {money(pay.p75, pay.currency)} a year"
        basis = f"Middle 50% of stated pay in {pay.postings_with_pay} postings."
    else:
        band = None
        basis = f"Only {pay.postings_with_pay} postings state pay, too few for a band."

    # Keep only skills the analysis actually found, in case the model adds its own.
    found = {s.name.lower(): s.name for s in analysis.skills.top_skills}
    skills = [found[s.lower()] for s in draft.top_skills if s.lower() in found][:5]
    if not skills:
        skills = [s.name for s in analysis.skills.top_skills[:3]]

    return MarketBrief(
        role=role,
        location=location,
        summary=draft.summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.job_title,
            salary_band=band,
            salary_band_basis=basis,
            top_skills=skills,
        ),
        hiring_outlook=HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason),
        run_notes=run_notes,
    )


def to_markdown(brief: MarketBrief) -> str:
    rec, notes = brief.recommendations, brief.run_notes
    lines = [
        f"# Talent market brief: {brief.role}, {brief.location}",
        "",
        brief.summary,
        "",
        f"**Hiring outlook: {brief.hiring_outlook.rating}.** {brief.hiring_outlook.reason}",
        "",
        "## Insights",
        "",
        "| Finding | Confidence | Postings |",
        "|---|---|---|",
        *[f"| {i.finding.replace('|', '/')} | {i.confidence} | {i.postings} |" for i in brief.insights],
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {rec.job_title}",
        f"- **Salary band:** {rec.salary_band or 'Not enough data'} ({rec.salary_band_basis})",
        f"- **Lead with these skills:** {', '.join(rec.top_skills) or 'Not enough data'}",
        "",
        "## Evidence",
        "",
        *[f"- {e}" for e in dict.fromkeys(e for i in brief.insights for e in i.evidence)],
        "",
        "## Run notes",
        "",
        f"- Postings found: {notes.postings_found}, analysed after relevance check: {notes.postings_analysed}",
        f"- Search plan: {', '.join(notes.search_plan.title_variants)} in "
        f"{notes.search_plan.location or 'the whole country'} ({notes.search_plan.country.upper()}), "
        f"last {notes.search_plan.max_days_old} days",
        *[f"- Search: {s}" for s in notes.searches],
        *[f"- Asked: {q.question} Answer: {q.answer}" for q in notes.questions],
        *[f"- {a}" for a in notes.assumptions],
        f"- Model: {notes.model}. Generated {notes.generated_at:%Y-%m-%d %H:%M} UTC.",
    ]
    return "\n".join(lines) + "\n"
