"""Run the agent in a terminal.

Usage: python -m scout.cli "Engineer, Texas"
"""

import sys
import uuid

from langgraph.types import Command

from scout.graph import build_graph


def main() -> None:
    raw_request = " ".join(sys.argv[1:]) or input("Hiring request: ")
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run

    result = graph.invoke({"raw_request": raw_request}, config)

    # Each time the graph pauses, ask the user and resume on the same thread.
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        answers = [input(f"\n{q}\n> ") for q in payload["questions"]]
        result = graph.invoke(Command(resume=answers), config)

    request = result["request"]
    print(f"\nRequest: {request.model_dump(exclude_none=True)}")
    for note in result.get("assumptions", []) + result.get("notes", []):
        print(f"Note: {note}")


if __name__ == "__main__":
    main()
