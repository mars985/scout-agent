"""Graph nodes. Each takes the state and returns only the fields it changes."""

import math
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout import prompts
from scout.llm import get_llm, structured_llm
from scout.models import Clarification, IntakeResult, Posting, SearchPlan
from scout.state import ScoutState, merge_postings
from scout.tools import search_jobs

MAX_CLARIFY_ROUNDS = 2
MIN_POSTINGS = 30  # fewer than this and medians and skill rankings get unreliable
MAX_BROADEN_RETRIES = 2


# --- Intake -------------------------------------------------------------------


def intake(state: ScoutState) -> dict:
    """Parse the request and decide whether to ask the user anything."""
    result: IntakeResult = structured_llm(IntakeResult).invoke(
        [SystemMessage(prompts.INTAKE), HumanMessage(_describe_request(state))]
    )

    rounds = state.get("clarify_rounds", 0)
    questions = [] if result.is_clear else result.questions
    notes = []

    if questions and rounds >= MAX_CLARIFY_ROUNDS:
        notes.append(
            f"Still unclear after {rounds} rounds of questions, so continued with the best reading: "
            f"{result.request.role} in {result.request.location or 'an unknown location'}."
        )
        questions = []

    update = {
        "request": result.request,
        "questions": questions,
        "assumptions": result.assumptions,
        "notes": notes,
    }
    if not questions and not result.request.location.strip():
        update["stop_reason"] = "No location was given, so there is no job market to search."
    return update


def _describe_request(state: ScoutState) -> str:
    lines = [f"Hiring request: {state['raw_request']}"]
    for c in state.get("clarifications", []):
        lines.append(f"Q: {c.question}\nA: {c.answer}")
    return "\n\n".join(lines)


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search", "stop"]:
    """Conditional edge: pause to ask, stop early, or carry on."""
    if state.get("questions"):
        return "clarify"
    if state.get("stop_reason"):
        return "stop"
    return "plan_search"


# --- Clarify (human in the loop) ---------------------------------------------


def clarify(state: ScoutState) -> dict:
    """Pause and show the questions. Resumes with Command(resume=answers)."""

    questions = state["questions"]
    answers = interrupt({"kind": "questions", "questions": questions})

    if isinstance(answers, str):  # one answer for all questions
        answers = [answers] * len(questions)

    return {
        "clarifications": [Clarification(question=q, answer=str(a)) for q, a in zip(questions, answers)],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "questions": [],
    }


# --- Plan the search, then let the user approve or edit it --------------------


def plan_search(state: ScoutState) -> dict:
    """Draft a search plan, or redraft it from the user's feedback."""
    parts = [f"Request: {state['request'].model_dump_json(exclude_none=True)}"]
    if state.get("assumptions"):
        parts.append("Assumptions: " + "; ".join(state["assumptions"]))
    if state.get("plan_feedback"):
        parts.append(f"Earlier plan: {state['plan'].model_dump_json()}")
        parts.append(f"User feedback on it: {state['plan_feedback']}")

    plan: SearchPlan = structured_llm(SearchPlan).invoke(
        [SystemMessage(prompts.PLAN), HumanMessage("\n\n".join(parts))]
    )
    return {"plan": plan, "plan_feedback": None}


APPROVALS = {"", "y", "yes", "ok", "approve", "approved"}


def review_plan(state: ScoutState) -> dict:
    """Pause and show the plan. Resume with "" to approve, or text describing changes."""
    feedback = interrupt({"kind": "plan", "plan": state["plan"].model_dump()})
    feedback = str(feedback or "").strip()

    if feedback.lower() in APPROVALS:
        return {"plan_approved": True}
    return {
        "plan_approved": False,
        "plan_feedback": feedback,
        "notes": [f"Search plan changed at the user's request: {feedback}"],
    }


def route_after_review(state: ScoutState) -> Literal["fetch", "plan_search"]:
    """Conditional edge: fetch with the approved plan, or redraft it."""
    return "fetch" if state.get("plan_approved") else "plan_search"


# --- Fetch postings, broadening the search if there are too few -------------


def fetch(state: ScoutState) -> dict:
    """Let the model call search_jobs for the plan, then collect the postings."""
    plan = state["plan"]
    attempt = state.get("fetch_attempts", 0) + 1
    per_title = min(200, max(50, math.ceil(plan.target_postings / len(plan.title_variants))))

    notes: list[str] = []
    try:
        model = get_llm().bind_tools([search_jobs]).with_retry(stop_after_attempt=3)
        reply = model.invoke(
            [
                SystemMessage(prompts.FETCH),
                HumanMessage(f"Plan: {plan.model_dump_json()}\n\nmax_results for each call: {per_title}"),
            ]
        )
        calls = reply.tool_calls
    except Exception as exc:  # the model is down or kept failing: search without it
        calls = []
        notes.append(f"The model could not plan the searches ({type(exc).__name__}).")

    if not calls:
        calls = _fallback_calls(plan, per_title)
        notes.append("Searched each title in the plan directly, without the model's tool calls.")

    found: list[Posting] = []
    log: list[str] = []
    for call in calls:
        try:
            message = search_jobs.invoke(call)  # a tool call in, a ToolMessage out
        except Exception as exc:  # e.g. the model sent arguments the tool rejects
            log.append(f"Search {call['args'].get('title', '?')!r} failed: {type(exc).__name__}.")
            continue
        log.append(message.content)
        found.extend(message.artifact or [])

    total = len(merge_postings(state.get("postings", []), found))
    if total < MIN_POSTINGS and attempt > MAX_BROADEN_RETRIES:
        notes.append(
            f"Only {total} postings found after {MAX_BROADEN_RETRIES} broader searches. "
            "The brief is based on these, so treat it as directional."
        )

    return {"postings": found, "fetch_attempts": attempt, "search_log": log, "notes": notes}


def _fallback_calls(plan: SearchPlan, per_title: int) -> list[dict]:
    return [
        {
            "type": "tool_call",
            "id": f"fallback-{i}",
            "name": search_jobs.name,
            "args": {
                "title": title,
                "country": plan.country,
                "location": plan.location,
                "distance_km": plan.distance_km,
                "max_days_old": plan.max_days_old,
                "match_in": plan.match_in,
                "max_results": per_title,
            },
        }
        for i, title in enumerate(plan.title_variants)
    ]


def route_after_fetch(state: ScoutState) -> Literal["analyse", "broaden"]:
    """Conditional edge: enough postings, or retries used up -> analyse. Otherwise broaden."""
    if len(state.get("postings", [])) >= MIN_POSTINGS:
        return "analyse"
    if state.get("fetch_attempts", 0) > MAX_BROADEN_RETRIES:
        return "analyse"
    return "broaden"


def broaden(state: ScoutState) -> dict:
    """Widen the plan with fixed rules, so every retry is predictable and explainable."""
    plan = state["plan"]

    if state["fetch_attempts"] == 1:
        new_plan = plan.model_copy(
            update={
                "match_in": "anywhere",
                "max_days_old": min(plan.max_days_old * 2, 90),
                "distance_km": min(plan.distance_km * 2, 100),
            }
        )
        change = (
            f"matched descriptions as well as titles, looked back {new_plan.max_days_old} days "
            f"and searched within {new_plan.distance_km} km"
        )
    else:
        new_plan = plan.model_copy(update={"location": None, "max_days_old": min(plan.max_days_old * 2, 180)})
        change = f"searched the whole country and looked back {new_plan.max_days_old} days"

    found = len(state.get("postings", []))
    return {
        "plan": new_plan,
        "notes": [f"Only {found} postings found, so the search was broadened: {change}."],
    }
