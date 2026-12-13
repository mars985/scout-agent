"""Tools the LLM can call."""

import math
from typing import Literal

from langchain_core.tools import tool

from scout.adzuna import RESULTS_PER_PAGE, AdzunaError, search_page
from scout.models import AdzunaCountry, Posting

MAX_RESULTS_PER_CALL = 200


@tool(response_format="content_and_artifact", parse_docstring=True)
def search_jobs(
    title: str,
    country: AdzunaCountry,
    location: str | None = None,
    distance_km: int = 25,
    max_days_old: int = 30,
    match_in: Literal["title", "anywhere"] = "title",
    max_results: int = 100,
) -> tuple[str, list[Posting]]:
    """Search live job postings on Adzuna for one job title.

    Call it once for each title variant. It reports how many postings it found.

    Args:
        title: One job title to search for, e.g. "Data Analyst".
        country: Adzuna country code, e.g. "in" for India or "us" for the United States.
        location: City or region inside the country. Leave empty to search the whole country.
        distance_km: Search radius around the location, in kilometres.
        max_days_old: Only return postings newer than this many days.
        match_in: "title" matches job titles only. "anywhere" also matches descriptions,
            which finds more postings but fewer relevant ones.
        max_results: The most postings to return, up to 200.
    """
    max_results = max(1, min(max_results, MAX_RESULTS_PER_CALL))
    where = f"{location}, {country.upper()}" if location else country.upper()

    postings: list[Posting] = []
    total_available = skipped = 0
    try:
        for page in range(1, math.ceil(max_results / RESULTS_PER_PAGE) + 1):
            result = search_page(
                title=title,
                country=country,
                location=location,
                distance_km=distance_km,
                max_days_old=max_days_old,
                match_in=match_in,
                page=page,
            )
            postings.extend(result.postings)
            total_available = result.total_available
            skipped += result.skipped
            if len(result.postings) + result.skipped < RESULTS_PER_PAGE:
                break  # last page
    except AdzunaError as exc:
        if not postings:
            return f"Search for '{title}' in {where} failed: {exc}", []
        note = f" Stopped early: {exc}"
    else:
        note = ""

    postings = postings[:max_results]
    summary = (
        f"Found {len(postings)} postings for '{title}' in {where} "
        f"({total_available} available on Adzuna, last {max_days_old} days)."
    )
    if skipped:
        summary += f" Skipped {skipped} incomplete postings."
    return summary + note, postings
