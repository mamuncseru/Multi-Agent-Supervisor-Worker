"""Single-agent baseline: one competent model call, wrapped in LangGraph.

The baseline gets the same model and an equally serious prompt as the
supervisor system — the comparison should isolate architecture, not prompt
effort.
"""

from __future__ import annotations

import time
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .llm import message_text, tracked_invoke
from .metrics import UsageTracker
from .results import RunResult
from .tasks import Task
from .tracing import Trace

BASELINE_SYSTEM_PROMPT = (
    "You are a senior generalist expert producing a final deliverable for a "
    "client. Read the task carefully, satisfy every stated requirement "
    "(format, length, sections, constraints), and get the details right — "
    "the work will be judged against a rubric of accuracy, completeness, and "
    "fitness for the stated audience. Respond with the deliverable only: no "
    "preamble, no meta-commentary."
)


class BaselineState(TypedDict):
    task_prompt: str
    output: str


def build_baseline_graph(model: BaseChatModel, tracker: UsageTracker,
                         trace: Trace | None = None):
    def agent(state: BaselineState) -> dict:
        if trace is not None:
            trace.event("node", name="baseline_agent")
        response = tracked_invoke(
            model,
            [SystemMessage(BASELINE_SYSTEM_PROMPT),
             HumanMessage(state["task_prompt"])],
            label="baseline", tracker=tracker, trace=trace,
        )
        return {"output": message_text(response)}

    return (
        StateGraph(BaselineState)
        .add_node("agent", agent)
        .add_edge(START, "agent")
        .add_edge("agent", END)
        .compile()
    )


def run_baseline(task: Task, model: BaseChatModel,
                 trace: Trace | None = None) -> RunResult:
    tracker = UsageTracker()
    graph = build_baseline_graph(model, tracker, trace)
    start = time.perf_counter()
    final_state = graph.invoke({"task_prompt": task.prompt, "output": ""})
    wall_time = time.perf_counter() - start
    if trace is not None:
        trace.event("final_output", system="baseline", task_id=task.id,
                    chars=len(final_state["output"]))
    return RunResult(
        system="baseline",
        task_id=task.id,
        output=final_state["output"],
        usage=tracker.summary(),
        wall_time_s=wall_time,
    )
