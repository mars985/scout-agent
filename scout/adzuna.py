"""A small client for the Adzuna job search API.

Docs: https://developer.adzuna.com/docs/search
"""

import re
import time
from dataclasses import dataclass, field
from typing import Literal

import httpx
from pydantic import ValidationError

from scout.config import load_settings
from scout.models import AdzunaCountry, Posting

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
RESULTS_PER_PAGE = 50  # the most Adzuna returns per page
MAX_ATTEMPTS = 3
RETRY_STATUSES = {429, 500, 502, 503, 504}  # worth retrying; other errors will not fix themselves
HTML_TAG = re.compile(r"<[^>]+>")


class AdzunaError(Exception):
    """Adzuna could not be reached or refused the request.

    The message never includes the request URL, because the URL contains the API key.
    """


@dataclass
class SearchResult:
    postings: list[Posting] = field(default_factory=list)
    total_available: int = 0  # how many matches Adzuna has in total
    skipped: int = 0  # postings dropped because they were missing required fields


def search_page(
    *,
    title: str,
    country: AdzunaCountry,
    location: str | None = None,
    distance_km: int = 25,
    max_days_old: int = 30,
    match_in: Literal["title", "anywhere"] = "title",
    page: int = 1,
    client: httpx.Client | None = None,
) -> SearchResult:
    """Fetch one page (up to 50) of postings."""
    settings = load_settings()
    params: dict[str, str | int] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "results_per_page": RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        # "title" matches the job title only; "anywhere" also matches the description
        "title_only" if match_in == "title" else "what_phrase": title,
    }
    if location:
        params["where"] = location
        params["distance"] = distance_km

    data = _get_json(f"{BASE_URL}/{country}/search/{page}", params, client)

    raw_results = data.get("results", [])
    postings = [p for p in map(_to_posting, raw_results) if p is not None]
    return SearchResult(
        postings=postings,
        total_available=int(data.get("count", 0)),
        skipped=len(raw_results) - len(postings),
    )


def _get_json(url: str, params: dict, client: httpx.Client | None) -> dict:
    """GET with retries for rate limits, server errors and timeouts."""
    http = client or httpx.Client(timeout=15)
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = http.get(url, params=params)
            except httpx.TransportError as exc:  # timeouts, DNS and connection errors
                problem = f"network error ({type(exc).__name__})"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError:
                        raise AdzunaError("Adzuna returned a response that is not valid JSON.") from None
                if response.status_code not in RETRY_STATUSES:
                    raise AdzunaError(f"Adzuna rejected the request (HTTP {response.status_code}).")
                problem = f"HTTP {response.status_code}"

            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** (attempt - 1))  # 1s, then 2s
        raise AdzunaError(f"Adzuna failed after {MAX_ATTEMPTS} attempts: {problem}.")
    finally:
        if client is None:
            http.close()


def _to_posting(raw: dict) -> Posting | None:
    """Turn one raw Adzuna result into a Posting, or None if it is unusable."""
    try:
        return Posting(
            id=str(raw["id"]),
            title=_strip_html(raw.get("title", "")),
            company=(raw.get("company") or {}).get("display_name"),
            location=(raw.get("location") or {}).get("display_name"),
            description=_strip_html(raw.get("description", "")),
            created=raw["created"],
            salary_min=raw.get("salary_min"),
            salary_max=raw.get("salary_max"),
            salary_is_predicted=raw.get("salary_is_predicted", "0"),
            contract_type=raw.get("contract_type"),
            contract_time=raw.get("contract_time"),
            url=raw.get("redirect_url", ""),
        )
    except (KeyError, ValidationError):
        return None


def _strip_html(text: str) -> str:
    """Adzuna wraps matched words in <strong> tags."""
    return HTML_TAG.sub("", text).strip()
