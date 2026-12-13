"""The graph state: the data every node can read and update."""

from operator import add
from typing import Annotated, TypedDict

from scout.models import Clarification, HiringRequest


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
    # Assumptions and warnings for the brief's run notes. Appended by any node.
    notes: Annotated[list[str], add]
