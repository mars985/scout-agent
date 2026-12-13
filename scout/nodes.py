"""Graph nodes. Each takes the state and returns only the fields it changes."""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout import prompts
from scout.llm import structured_llm
from scout.models import Clarification, IntakeResult
from scout.state import ScoutState

MAX_CLARIFY_ROUNDS = 2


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

    return {
        "request": result.request,
        "questions": questions,
        "assumptions": result.assumptions,
        "notes": notes,
    }


def _describe_request(state: ScoutState) -> str:
    lines = [f"Hiring request: {state['raw_request']}"]
    for c in state.get("clarifications", []):
        lines.append(f"Q: {c.question}\nA: {c.answer}")
    return "\n\n".join(lines)


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Conditional edge: pause to ask, or carry on."""
    return "clarify" if state.get("questions") else "plan_search"


# --- Clarify (human in the loop) ---------------------------------------------


def clarify(state: ScoutState) -> dict:
    """Pause and show the questions. Resumes with Command(resume=answers)."""
    
    questions = state["questions"]
    answers = interrupt({"questions": questions})

    if isinstance(answers, str):  # one answer for all questions
        answers = [answers] * len(questions)

    return {
        "clarifications": [Clarification(question=q, answer=str(a)) for q, a in zip(questions, answers)],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "questions": [],
    }
