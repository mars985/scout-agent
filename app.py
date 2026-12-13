"""Web front end for the agent. Run locally with: streamlit run app.py

It drives the same graph as scout/cli.py. Streamlit re-runs this whole script on every click,
so anything that must survive between clicks lives in st.session_state (per browser tab)
or st.cache_resource (shared by the whole server).
"""

import hmac
import os
import uuid

import streamlit as st
from langgraph.types import Command

import scout.config  # noqa: F401  (loads .env, so APP_ACCESS_CODE is visible locally)
from scout.brief import to_markdown
from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")


@st.cache_resource
def get_graph():
    """One graph, and so one MemorySaver, for the whole server. Runs are kept apart by thread_id."""
    return build_graph()


# --- Access code -------------------------------------------------------------


def check_access() -> bool:
    expected = os.getenv("APP_ACCESS_CODE", "").strip()
    if not expected:
        st.error("APP_ACCESS_CODE is not set, so the app is locked. Add it to .env or the app's secrets.")
        return False
    if st.session_state.get("unlocked"):
        return True

    with st.form("access"):
        code = st.text_input("Access code", type="password")
        if st.form_submit_button("Enter"):
            # compare_digest takes the same time whether the first character or the last one is wrong
            if hmac.compare_digest(code.strip(), expected):
                st.session_state.unlocked = True
                st.rerun()
            st.error("That code isn't right.")
    return False


# --- Running the graph ------------------------------------------------------


def run(graph_input) -> None:
    """Invoke or resume the graph on this tab's thread, and store where it stopped."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    try:
        with st.spinner("Working on it. A full run takes about a minute."):
            st.session_state.result = get_graph().invoke(graph_input, config)
        st.session_state.error = None
    except Exception as exc:  # e.g. the LLM provider's quota ran out mid-run
        st.session_state.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    st.rerun()


def start_over() -> None:
    for key in ("thread_id", "result", "error"):
        st.session_state.pop(key, None)


def show_questions(payload: dict) -> None:
    st.subheader("A few questions first")
    with st.form("questions"):
        answers = [st.text_input(q, key=f"q-{i}") for i, q in enumerate(payload["questions"])]
        if st.form_submit_button("Continue"):
            run(Command(resume=answers))


def show_plan(payload: dict) -> None:
    st.subheader("Search plan")
    st.table({"Setting": list(payload["plan"]), "Value": [str(v) for v in payload["plan"].values()]})
    with st.form("plan"):
        changes = st.text_input("Anything to change? Leave empty to approve.",
                                placeholder="e.g. only the last 14 days")
        if st.form_submit_button("Continue"):
            run(Command(resume=changes))


def show_result(result: dict) -> None:
    if brief := result.get("brief"):
        markdown = to_markdown(brief)
        st.markdown(markdown)
        left, right = st.columns(2)
        left.download_button("Download Markdown", markdown, "brief.md", "text/markdown")
        right.download_button("Download JSON", brief.model_dump_json(indent=2), "brief.json", "application/json")
        return

    st.warning(result.get("stop_reason") or "The run ended without a brief.")
    for note in result.get("assumptions", []) + result.get("notes", []):
        st.caption(note)


# --- Page --------------------------------------------------------------------

st.title("Talent Market Scout")
st.caption("Turns a hiring request into a market brief from live Adzuna job postings.")

if check_access():
    if "thread_id" not in st.session_state:
        with st.form("request"):
            request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
            if st.form_submit_button("Start") and request.strip():
                st.session_state.thread_id = str(uuid.uuid4())  # one thread per run
                run({"raw_request": request.strip()})

    elif st.session_state.get("error"):
        st.error(f"The run stopped: {st.session_state.error}")

    elif "__interrupt__" in (result := st.session_state.result):
        payload = result["__interrupt__"][0].value
        if payload["kind"] == "questions":
            show_questions(payload)
        else:
            show_plan(payload)

    else:
        show_result(result)

    if "thread_id" in st.session_state:
        st.button("Start a new request", on_click=start_over)
