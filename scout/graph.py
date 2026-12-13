"""Wires the nodes into a LangGraph StateGraph."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.models import (
    Clarification,
    Count,
    DemandStats,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketAnalysis,
    MarketBrief,
    PayStats,
    Posting,
    Recommendations,
    RunNotes,
    SearchPlan,
    SkillStats,
)
from scout.nodes import (
    analyse,
    broaden,
    clarify,
    fetch,
    intake,
    plan_search,
    review_plan,
    route_after_analyse,
    route_after_fetch,
    route_after_intake,
    route_after_plan,
    route_after_review,
    write_brief,
)
from scout.state import ScoutState

# Our own classes stored in state. The checkpointer only loads classes it is told to trust.
STATE_TYPES = [
    HiringRequest, Clarification, SearchPlan, Posting,
    MarketAnalysis, DemandStats, PayStats, SkillStats, Count,
    MarketBrief, Insight, Recommendations, HiringOutlook, RunNotes,
]


def default_checkpointer() -> MemorySaver:
    allowed = [(cls.__module__, cls.__name__) for cls in STATE_TYPES]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake)
    builder.add_node("clarify", clarify)
    builder.add_node("plan_search", plan_search)
    builder.add_node("review_plan", review_plan)
    builder.add_node("fetch", fetch)
    builder.add_node("broaden", broaden)
    builder.add_node("analyse", analyse)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search", "stop": END},
    )
    builder.add_edge("clarify", "intake")  # re-check the request with the answers

    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"review_plan": "review_plan", "stop": END},
    )
    builder.add_conditional_edges(
        "review_plan",
        route_after_review,
        {"fetch": "fetch", "plan_search": "plan_search"},
    )

    builder.add_conditional_edges(
        "fetch",
        route_after_fetch,
        {"analyse": "analyse", "broaden": "broaden"},
    )
    builder.add_edge("broaden", "fetch")

    builder.add_conditional_edges(
        "analyse",
        route_after_analyse,
        {"write_brief": "write_brief", "stop": END},
    )
    builder.add_edge("write_brief", END)

    # The checkpointer saves state after every node
    return builder.compile(checkpointer=checkpointer or default_checkpointer())
