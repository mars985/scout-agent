"""Run the agent in a terminal.

Usage: python -m scout.cli "Engineer, Texas"
"""

import sys
import uuid

from langgraph.types import Command

from scout.graph import build_graph


def ask(payload: dict):
    """Show what the graph paused for and return the user's answer."""
    if payload["kind"] == "questions":
        return [input(f"\n{q}\n> ") for q in payload["questions"]]

    if payload["kind"] == "plan":
        print("\nSearch plan:")
        for key, value in payload["plan"].items():
            print(f"  {key}: {value}")
        return input("Press Enter to approve, or describe what to change:\n> ")

    raise ValueError(f"Unknown pause: {payload['kind']}")


def main() -> None:
    raw_request = " ".join(sys.argv[1:]) or input("Hiring request: ")
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run

    try:
        result = graph.invoke({"raw_request": raw_request}, config)

        # Each time the graph pauses, ask the user and resume on the same thread.
        while "__interrupt__" in result:
            answer = ask(result["__interrupt__"][0].value)
            result = graph.invoke(Command(resume=answer), config)
    except Exception as exc:  # e.g. the LLM provider's quota ran out mid-run
        sys.exit(f"\nThe run stopped: {type(exc).__name__}: {str(exc)[:300]}")

    print(f"\nRequest: {result['request'].model_dump(exclude_none=True)}")
    if result.get("stop_reason"):
        print(f"Stopped: {result['stop_reason']}")
    for line in result.get("search_log", []):
        print(f"Search: {line}")
    if result.get("fetch_attempts"):
        print(f"Postings after removing duplicates: {len(result['postings'])}")
    if analysis := result.get("analysis"):
        print(f"\nAnalysis:\n{analysis.model_dump_json(indent=2)}\n")
    for note in result.get("assumptions", []) + result.get("notes", []):
        print(f"Note: {note}")


if __name__ == "__main__":
    main()
