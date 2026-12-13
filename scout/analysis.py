"""Market statistics computed in plain Python, so every number traces back to postings."""

import statistics
from collections import Counter
from datetime import datetime, timezone

from scout.models import AdzunaCountry, Count, DemandStats, PayStats, Posting

CURRENCY: dict[str, str] = {
    "us": "USD", "gb": "GBP", "in": "INR", "au": "AUD", "ca": "CAD", "nz": "NZD", "sg": "SGD",
    "ch": "CHF", "br": "BRL", "mx": "MXN", "pl": "PLN", "za": "ZAR",
    "at": "EUR", "be": "EUR", "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR",
}

# Adzuna reports almost all pay as annual. As a safety net, per currency:
# below the first number a value is taken as hourly; from the second it is annual; in between it is unclear.
HOURLY_BELOW_ANNUAL_FROM: dict[str, tuple[float, float]] = {
    "INR": (2_000, 100_000),
    "BRL": (300, 15_000),
    "MXN": (1_000, 60_000),
    "PLN": (300, 20_000),
    "ZAR": (1_000, 60_000),
}
DEFAULT_LIMITS = (200, 10_000)  # USD, GBP, EUR and similar
WORK_HOURS_PER_YEAR = 2_080  # 40 hours x 52 weeks

TOP_EMPLOYERS = 5


# --- Demand -----------------------------------------------------------------


def demand_stats(postings: list[Posting], now: datetime | None = None) -> DemandStats:
    now = now or datetime.now(timezone.utc)
    # max(0, ...): a posting stamped a few hours "ahead" (time zones) would otherwise be -1 days old
    ages = [max(0, (now - p.created).days) for p in postings]

    employers = Counter(p.company.strip() for p in postings if p.company and p.company.strip())
    top = employers.most_common(TOP_EMPLOYERS)
    titles = Counter(" ".join(p.title.split()) for p in postings)

    return DemandStats(
        relevant_postings=len(postings),
        posted_last_7_days=sum(age <= 7 for age in ages),
        posted_last_30_days=sum(age <= 30 for age in ages),
        newest_days_ago=min(ages, default=None),
        oldest_days_ago=max(ages, default=None),
        distinct_employers=len(employers),
        top_employers=[Count(name=name, postings=n) for name, n in top],
        top_employers_share=_share(sum(n for _, n in top), len(postings)),
        top_titles=[Count(name=name, postings=n) for name, n in titles.most_common(5)],
        contract_types=dict(Counter(p.contract_type or "unknown" for p in postings)),
        contract_times=dict(Counter(p.contract_time or "unknown" for p in postings)),
    )


# --- Pay --------------------------------------------------------------------


def pay_stats(postings: list[Posting], country: AdzunaCountry) -> PayStats:
    currency = CURRENCY[country]
    hourly_below, annual_from = HOURLY_BELOW_ANNUAL_FROM.get(currency, DEFAULT_LIMITS)

    annual: list[float] = []
    estimated = hourly = unclear = 0
    for p in postings:
        value = _pay_value(p)
        if value is None:
            continue
        if p.salary_is_predicted:
            estimated += 1
        elif value >= annual_from:
            annual.append(value)
        elif value < hourly_below:
            annual.append(value * WORK_HOURS_PER_YEAR)
            hourly += 1
        else:
            unclear += 1

    stats = PayStats(
        currency=currency,
        postings_with_pay=len(annual),
        disclosure_rate=_share(len(annual), len(postings)),
        estimated_by_adzuna=estimated,
        converted_from_hourly=hourly,
        dropped_unclear=unclear,
    )
    if annual:
        stats.median = round(statistics.median(annual))
    if len(annual) >= 2:
        p25, _, p75 = statistics.quantiles(annual, n=4, method="inclusive")
        stats.p25, stats.p75 = round(p25), round(p75)
    return stats


def _pay_value(p: Posting) -> float | None:
    """The midpoint of the posting's range, or the one end it gives."""
    ends = [v for v in (p.salary_min, p.salary_max) if v]
    return sum(ends) / len(ends) if ends else None


# --- Skills -----------------------------------------------------------------

# Spellings that mean the same skill, all mapped to one name. Keys are lowercase.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL",
    "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "js": "JavaScript", "javascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react.js": "React", "reactjs": "React",
    "k8s": "Kubernetes",
    "amazon web services": "AWS", "aws": "AWS",
    "gcp": "Google Cloud", "google cloud platform": "Google Cloud",
    "ms azure": "Azure", "microsoft azure": "Azure",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI",
    "nlp": "NLP", "natural language processing": "NLP",
    "ci/cd": "CI/CD", "cicd": "CI/CD",
    "autocad": "AutoCAD", "auto cad": "AutoCAD",
}


def count_skills(skills_per_posting: list[list[str]], top: int = 10) -> list[Count]:
    """Count how many postings ask for each skill. A skill counts once per posting."""
    counts: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}

    for skills in skills_per_posting:
        names: dict[str, str] = {}
        for skill in skills:
            if skill and skill.strip():
                name = _canonical(skill)
                names.setdefault(name.lower(), name)  # keep the first spelling seen
        for key, name in names.items():
            counts[key] += 1
            spellings.setdefault(key, Counter())[name] += 1

    return [
        Count(name=spellings[key].most_common(1)[0][0], postings=n)
        for key, n in counts.most_common(top)
    ]


def _canonical(skill: str) -> str:
    cleaned = " ".join(skill.strip().split())
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def _share(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0.0
