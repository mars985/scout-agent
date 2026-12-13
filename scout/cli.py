"""Run the agent in a terminal.

Usage: python -m scout.cli "Engineer, Texas" [--out output]
"""

import argparse
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

from langgraph.types import Command

from scout.brief import to_markdown
from scout.graph import build_graph
from scout.models import MarketBrief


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
    parser = argparse.ArgumentParser(description="Turn a hiring request into a talent market brief.")
    parser.add_argument("request", nargs="*", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--out", default="output", help="folder to save the brief in")
    args = parser.parse_args()
    raw_request = " ".join(args.request) or input("Hiring request: ")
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

    if brief := result.get("brief"):
        markdown = to_markdown(brief)
        folder = save_brief(brief, markdown, Path(args.out))
        print(f"\n{markdown}\nSaved to {folder}")
    else:
        for note in result.get("assumptions", []) + result.get("notes", []):
            print(f"Note: {note}")


def save_brief(brief: MarketBrief, markdown: str, out: Path) -> Path:
    """Write brief.json and brief.md to a new folder named after the time and the request."""
    slug = re.sub(r"[^a-z0-9]+", "-", f"{brief.role} {brief.location}".lower()).strip("-")
    folder = out / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(markdown, encoding="utf-8")
    return folder


if __name__ == "__main__":
    main()
