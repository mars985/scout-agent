"""Wires the nodes into a LangGraph StateGraph."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.models import Clarification, HiringRequest
from scout.nodes import clarify, intake, route_after_intake
from scout.state import ScoutState

# Our own classes stored in state. The checkpointer only loads classes it is told to trust.
STATE_TYPES = [HiringRequest, Clarification]


def default_checkpointer() -> MemorySaver:
    allowed = [(cls.__module__, cls.__name__) for cls in STATE_TYPES]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake)
    builder.add_node("clarify", clarify)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": END},
    )
    builder.add_edge("clarify", "intake")  # re-check the request with the answers

    # The checkpointer saves state after every node
    return builder.compile(checkpointer=checkpointer or default_checkpointer())
