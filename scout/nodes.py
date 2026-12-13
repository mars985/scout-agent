"""Graph nodes. Each takes the state and returns only the fields it changes."""

import math
from datetime import datetime, timezone
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout import prompts
from scout.brief import assemble, build_facts, describe_facts
from scout.analysis import count_skills, demand_stats, pay_stats
from scout.config import load_settings
from scout.llm import structured_llm, tool_llm
from scout.models import (
    BatchReading,
    BriefDraft,
    Clarification,
    IntakeResult,
    MarketAnalysis,
    PlanResult,
    Posting,
    PostingReading,
    RunNotes,
    SearchPlan,
    SkillStats,
)
from scout.state import ScoutState, merge_postings
from scout.tools import search_jobs

MAX_CLARIFY_ROUNDS = 2
MIN_POSTINGS = 30  # fewer than this and medians and skill rankings get unreliable
MAX_BROADEN_RETRIES = 2
BATCH_SIZE = 50  # postings per LLM call when reading them
DESCRIPTION_CHARS = 600  # Adzuna snippets are about 500 characters anyway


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

    result: PlanResult = structured_llm(PlanResult).invoke(
        [SystemMessage(prompts.PLAN), HumanMessage("\n\n".join(parts))]
    )
    if not result.covered or result.plan is None:
        return {"stop_reason": f"Adzuna has no job postings for {result.country}, so there is no data to analyse."}
    return {"plan": result.plan, "plan_feedback": None}


def route_after_plan(state: ScoutState) -> Literal["review_plan", "stop"]:
    """Conditional edge: show the plan, or stop if the country has no data."""
    return "stop" if state.get("stop_reason") else "review_plan"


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
        model = tool_llm([search_jobs])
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


# --- Analyse ------------------------------------------------------------------


def analyse(state: ScoutState) -> dict:
    """Have the model read the postings in batches, then compute the statistics in Python."""
    postings = state.get("postings", [])
    if not postings:
        return {"stop_reason": "No job postings were found, even after broadening the search."}

    role = state["request"].role
    readings: dict[str, PostingReading] = {}
    unread = 0
    for start in range(0, len(postings), BATCH_SIZE):
        batch = postings[start : start + BATCH_SIZE]
        try:
            result: BatchReading = structured_llm(BatchReading).invoke(
                [SystemMessage(prompts.READ_POSTINGS), HumanMessage(_describe_batch(role, batch))]
            )
        except Exception:  # keep going: the stats still work without this batch's skills
            unread += len(batch)
            continue
        for reading in result.postings:
            if 1 <= reading.ref <= len(batch):  # ignore numbers the model made up
                readings[batch[reading.ref - 1].id] = reading

    # A posting the model could not read is kept: we only drop what it judged irrelevant.
    relevant = [p for p in postings if p.id not in readings or readings[p.id].relevant]
    notes = []
    if dropped := len(postings) - len(relevant):
        notes.append(f"Left out {dropped} of {len(postings)} postings that were not for this role.")
    if unread:
        notes.append(f"Could not read skills from {unread} postings, so skill counts leave them out.")
    if not relevant:
        return {"stop_reason": "None of the postings found were for this role.", "notes": notes}

    skills = [readings[p.id].skills for p in relevant if p.id in readings]
    country = state["plan"].country
    analysis = MarketAnalysis(
        demand=demand_stats(relevant),
        pay=pay_stats(relevant, country),
        skills=SkillStats(postings_read=len(skills), top_skills=count_skills(skills)),
    )
    notes += _pay_notes(analysis, state["request"].currency)
    return {"analysis": analysis, "notes": notes}


def _describe_batch(role: str, batch: list[Posting]) -> str:
    lines = [f"Requested role: {role}", ""]
    for i, p in enumerate(batch, start=1):
        lines.append(f"[{i}] {p.title} | {p.company or 'unknown employer'}\n{p.description[:DESCRIPTION_CHARS]}")
    return "\n\n".join(lines)


def _pay_notes(analysis: MarketAnalysis, wanted_currency: str | None) -> list[str]:
    pay = analysis.pay
    notes = []
    if pay.estimated_by_adzuna:
        notes.append(f"Left {pay.estimated_by_adzuna} salaries estimated by Adzuna out of the pay figures.")
    if pay.converted_from_hourly:
        notes.append(f"Converted {pay.converted_from_hourly} hourly rates to annual pay at 2,080 hours a year.")
    if pay.dropped_unclear:
        notes.append(f"Left out {pay.dropped_unclear} pay values that were neither clearly hourly nor annual.")
    if wanted_currency and wanted_currency.upper() != pay.currency:
        notes.append(f"Pay is in {pay.currency}, the postings' currency. It was not converted to {wanted_currency}.")
    return notes


def route_after_analyse(state: ScoutState) -> Literal["write_brief", "stop"]:
    """Conditional edge: nothing usable to write about -> stop."""
    return "stop" if state.get("stop_reason") else "write_brief"


# --- Write the brief ----------------------------------------------------------


def write_brief(state: ScoutState) -> dict:
    """The LLM words the brief around facts computed in Python; code adds numbers and confidence."""
    request, analysis = state["request"], state["analysis"]
    facts = build_facts(analysis)

    draft: BriefDraft = structured_llm(BriefDraft).invoke(
        [
            SystemMessage(prompts.WRITE_BRIEF),
            HumanMessage(f"Role: {request.role}\nLocation: {request.location}\n\nFacts:\n{describe_facts(facts)}"),
        ]
    )

    run_notes = RunNotes(
        questions=state.get("clarifications", []),
        search_plan=state["plan"],
        searches=state.get("search_log", []),
        postings_found=len(state.get("postings", [])),
        postings_analysed=analysis.demand.relevant_postings,
        assumptions=state.get("assumptions", []) + state.get("notes", []),
        model=_model_names(),
        generated_at=datetime.now(timezone.utc),
    )
    brief = assemble(draft, facts, analysis, request.role, request.location, run_notes)
    return {"brief": brief}


def _model_names() -> str:
    settings = load_settings()
    if settings.llm_fallback_model:
        return f"{settings.llm_model} (fallback: {settings.llm_fallback_model})"
    return settings.llm_model
