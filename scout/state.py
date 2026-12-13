"""The graph state: the data every node can read and update."""

from operator import add
from typing import Annotated, TypedDict

from scout.models import Clarification, HiringRequest, MarketAnalysis, MarketBrief, Posting, SearchPlan


def merge_postings(existing: list[Posting], new: list[Posting]) -> list[Posting]:
    """Reducer: add new postings, skipping any we already have."""
    seen = {p.dedupe_key for p in existing}
    merged = list(existing)
    for posting in new:
        if posting.dedupe_key not in seen:
            seen.add(posting.dedupe_key)
            merged.append(posting)
    return merged


class ScoutState(TypedDict, total=False):
    # The user's request exactly as typed.
    raw_request: str
    # The request as the LLM understands it, updated after each clarification round.
    request: HiringRequest
    # Questions waiting for the user. Empty means the request is clear enough.
    questions: list[str]
    # Every question asked and its answer. Appended.
    clarifications: Annotated[list[Clarification], add]
    # How many times we have paused to ask.
    clarify_rounds: int
    # What intake assumed instead of asking. Replaced (not appended) each time intake runs,
    # so a re-run after clarification does not repeat old assumptions.
    assumptions: list[str]
    # Set when the run cannot continue, e.g. no location. The graph ends early.
    stop_reason: str | None

    # The search plan, its approval, and the user's requested changes if any.
    plan: SearchPlan
    plan_approved: bool
    plan_feedback: str | None

    # All postings found so far. merge_postings appends and removes duplicates.
    postings: Annotated[list[Posting], merge_postings]
    # How many times fetch has run: 1 is the first search, 2 and 3 are broader retries.
    fetch_attempts: int
    # One line per search call, for the run notes.
    search_log: Annotated[list[str], add]

    # Statistics about the relevant postings, computed by analyse.
    analysis: MarketAnalysis
    # The finished brief, written by write_brief.
    brief: MarketBrief

    # Assumptions and warnings for the brief's run notes. Appended by any node.
    notes: Annotated[list[str], add]
