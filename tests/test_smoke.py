"""Phase 0 smoke test: the LangGraph toolchain works in this venv."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import multi_agent_system


class State(TypedDict):
    value: int


def test_package_importable():
    assert multi_agent_system.__version__


def test_trivial_graph_runs():
    def double(state: State) -> dict:
        return {"value": state["value"] * 2}

    def add_one(state: State) -> dict:
        return {"value": state["value"] + 1}

    graph = (
        StateGraph(State)
        .add_node("double", double)
        .add_node("add_one", add_one)
        .add_edge(START, "double")
        .add_edge("double", "add_one")
        .add_edge("add_one", END)
        .compile()
    )
    assert graph.invoke({"value": 20})["value"] == 41


def test_langchain_anthropic_importable():
    from langchain_anthropic import ChatAnthropic  # noqa: F401
