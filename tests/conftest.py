"""Shared test helpers. No test calls a real LLM or the Adzuna API."""

from datetime import datetime, timedelta, timezone

import pytest

from scout.models import Posting

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def make_posting(i: int, **fields) -> Posting:
    defaults = {
        "id": str(i),
        "title": f"Data Analyst {i}",
        "company": f"Company {i}",
        "location": "Bangalore",
        "created": NOW - timedelta(days=2),
        "url": f"https://example.com/{i}",
    }
    return Posting(**(defaults | fields))


class FakeModel:
    """Stands in for structured_llm(schema): invoke() calls a function we choose per schema."""

    def __init__(self, handler):
        self.handler = handler

    def invoke(self, messages):
        return self.handler(messages[-1].content)


@pytest.fixture
def fake_llm(monkeypatch):
    """Map a schema to a function of the prompt text, e.g. fake_llm[IntakeResult] = lambda text: ..."""
    handlers = {}
    monkeypatch.setattr("scout.nodes.structured_llm", lambda schema: FakeModel(handlers[schema]))
    return handlers
