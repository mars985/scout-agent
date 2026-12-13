"""Drives app.py with Streamlit's AppTest, with a fake LLM, so no real API is called."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from scout.models import HiringRequest, IntakeResult, PlanResult, SearchPlan

PLAN = SearchPlan(title_variants=["Software Engineer"], country="us", location="Austin")


@pytest.fixture
def app(monkeypatch, fake_llm):
    monkeypatch.setenv("APP_ACCESS_CODE", "letmein")
    st.cache_resource.clear()  # a fresh graph for each test

    def intake(text):
        if "Q:" in text:
            return IntakeResult(request=HiringRequest(role="Software Engineer", location="Austin"), is_clear=True)
        return IntakeResult(request=HiringRequest(role="Engineer", location="Texas"), is_clear=False,
                            questions=["Which kind of engineer?", "Which city?"])

    fake_llm[IntakeResult] = intake
    fake_llm[PlanResult] = lambda text: PlanResult(country="United States", covered=True, plan=PLAN)
    return AppTest.from_file("../app.py", default_timeout=30)


def unlock(at, code="letmein"):
    at.run()
    at.text_input[0].input(code)
    at.button[0].click().run()


def test_wrong_code_keeps_the_app_locked(app):
    unlock(app, "wrong")
    assert "isn't right" in app.error[0].value
    assert app.text_input[0].label == "Access code"


def test_no_code_configured_locks_the_app(app, monkeypatch):
    monkeypatch.setenv("APP_ACCESS_CODE", "")
    app.run()
    assert "APP_ACCESS_CODE is not set" in app.error[0].value
    assert not app.text_input


def test_vague_request_asks_questions_then_shows_the_plan(app):
    unlock(app)
    app.text_input[0].input("Engineer, Texas")
    app.button[0].click().run()

    assert [t.label for t in app.text_input] == ["Which kind of engineer?", "Which city?"]

    app.text_input[0].input("software")
    app.text_input[1].input("Austin")
    app.button[0].click().run()

    assert app.subheader[0].value == "Search plan"
    assert "Software Engineer" in str(app.table[0].value)
