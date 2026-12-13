from langchain_core.messages import ToolMessage
from langgraph.types import Command

from scout import nodes
from scout.graph import build_graph
from scout.models import BatchReading, HiringRequest, IntakeResult, PlanResult, PostingReading, SearchPlan
from scout.state import merge_postings
from tests.conftest import make_posting

PLAN = SearchPlan(title_variants=["Data Analyst", "BI Analyst"], country="in", location="Bangalore")


# --- Human in the loop --------------------------------------------------------


def test_vague_request_pauses_then_resumes_with_the_answers(fake_llm):
    def intake(text):
        if "Q:" in text:  # answers are in the prompt: now it is clear
            return IntakeResult(request=HiringRequest(role="Software Engineer", location="Austin"), is_clear=True)
        return IntakeResult(
            request=HiringRequest(role="Engineer", location="Texas"),
            is_clear=False,
            questions=["Which kind of engineer?", "Which city?"],
        )

    fake_llm[IntakeResult] = intake
    fake_llm[PlanResult] = lambda text: PlanResult(country="United States", covered=True, plan=PLAN)

    graph = build_graph()
    config = {"configurable": {"thread_id": "t1"}}

    result = graph.invoke({"raw_request": "Engineer, Texas"}, config)
    assert result["__interrupt__"][0].value["questions"] == ["Which kind of engineer?", "Which city?"]

    result = graph.invoke(Command(resume=["software", "Austin"]), config)  # same thread resumes

    assert result["request"].role == "Software Engineer"
    assert [c.answer for c in result["clarifications"]] == ["software", "Austin"]
    assert result["__interrupt__"][0].value["kind"] == "plan"  # now paused for plan approval


def test_unknown_location_stops_early(fake_llm):
    fake_llm[IntakeResult] = lambda text: IntakeResult(
        request=HiringRequest(role="Software Engineer", location=""), is_clear=True
    )
    result = build_graph().invoke({"raw_request": "Engineer"}, {"configurable": {"thread_id": "t2"}})
    assert "No location" in result["stop_reason"]
    assert "plan" not in result


def test_country_without_adzuna_data_stops(fake_llm):
    fake_llm[IntakeResult] = lambda text: IntakeResult(
        request=HiringRequest(role="Data Analyst", location="Tokyo"), is_clear=True
    )
    fake_llm[PlanResult] = lambda text: PlanResult(country="Japan", covered=False)
    result = build_graph().invoke({"raw_request": "Data Analyst, Tokyo"}, {"configurable": {"thread_id": "t3"}})
    assert "Japan" in result["stop_reason"]


# --- Fetching and broadening --------------------------------------------------


def test_duplicates_are_removed_by_the_state_reducer():
    a = make_posting(1, title="Data Analyst", company="Acme")
    repost = make_posting(2, title="Data Analyst", company="Acme")  # new id, same job
    assert merge_postings([a], [repost, make_posting(3)]) == [a, make_posting(3)]


def test_enough_postings_routing():
    many = [make_posting(i) for i in range(nodes.MIN_POSTINGS)]
    assert nodes.route_after_fetch({"postings": many, "fetch_attempts": 1}) == "analyse"
    assert nodes.route_after_fetch({"postings": many[:5], "fetch_attempts": 1}) == "broaden"
    assert nodes.route_after_fetch({"postings": many[:5], "fetch_attempts": 3}) == "analyse"  # retries used up


def test_broaden_widens_then_searches_the_whole_country():
    first = nodes.broaden({"plan": PLAN, "fetch_attempts": 1, "postings": []})["plan"]
    assert (first.match_in, first.max_days_old, first.location) == ("anywhere", 60, "Bangalore")
    second = nodes.broaden({"plan": first, "fetch_attempts": 2, "postings": []})["plan"]
    assert second.location is None


class FakeSearchTool:
    name = "search_jobs"

    def __init__(self):
        self.titles = []

    def invoke(self, call):
        self.titles.append(call["args"]["title"])
        return ToolMessage(content="Found 1", tool_call_id=call["id"], artifact=[make_posting(len(self.titles))])


def test_fetch_searches_without_the_model_when_the_model_fails(monkeypatch):
    def broken_llm(tools):
        raise RuntimeError("quota exceeded")

    tool = FakeSearchTool()
    monkeypatch.setattr(nodes, "tool_llm", broken_llm)
    monkeypatch.setattr(nodes, "search_jobs", tool)

    update = nodes.fetch({"plan": PLAN})

    assert tool.titles == ["Data Analyst", "BI Analyst"]
    assert len(update["postings"]) == 2
    assert any("could not plan" in note for note in update["notes"])


# --- Analysis -----------------------------------------------------------------


def test_more_than_200_postings_are_read_in_batches(fake_llm):
    calls = []

    def read(text):
        calls.append(text)
        count = text.count("\n[")  # postings in this batch
        return BatchReading(postings=[PostingReading(ref=i, relevant=True, skills=["SQL"]) for i in range(1, count + 1)])

    fake_llm[BatchReading] = read
    postings = [make_posting(i) for i in range(220)]
    state = {"postings": postings, "request": HiringRequest(role="Data Analyst", location="Bangalore"), "plan": PLAN}

    update = nodes.analyse(state)

    assert len(calls) == 5  # 50 + 50 + 50 + 50 + 20
    assert update["analysis"].skills.postings_read == 220
    assert update["analysis"].skills.top_skills[0].postings == 220


def test_a_failed_batch_keeps_its_postings_and_says_so(fake_llm):
    def read(text):
        raise ValueError("malformed output")

    fake_llm[BatchReading] = read
    state = {
        "postings": [make_posting(i) for i in range(3)],
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "plan": PLAN,
    }
    update = nodes.analyse(state)
    assert update["analysis"].demand.relevant_postings == 3
    assert any("Could not read skills from 3" in n for n in update["notes"])


def test_no_postings_stops_instead_of_writing_an_empty_brief():
    update = nodes.analyse({"postings": []})
    assert nodes.route_after_analyse(update) == "stop"
