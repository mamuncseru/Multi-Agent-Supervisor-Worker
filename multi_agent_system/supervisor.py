"""Supervisor-worker system in LangGraph.

Topology::

    START -> planner -> research -> write -> critic --approve/cap--> finalize -> END
                                      ^________revise________|

Context isolation: no worker ever sees another worker's conversation. The
supervisor passes *artifacts* explicitly —

* the **planner** sees the task and emits self-contained worker briefs;
* each **researcher** sees only its own brief (not the task, not the other
  briefs — everything it needs must be in the brief);
* the **writer** sees the original task, the writing brief, and the compiled
  research notes (plus critic feedback and its previous draft on revision);
* the **critic** sees the original task and the draft, and gates the output:
  approve, or revise with actionable feedback, capped at
  ``config.max_revisions`` rewrites.
"""

from __future__ import annotations

import time
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .config import Config
from .llm import message_text, tracked_invoke, tracked_structured
from .metrics import UsageTracker
from .results import RunResult
from .tasks import Task
from .tracing import Trace

MAX_RESEARCH_SUBTASKS = 3


# --------------------------------------------------------------------------
# Structured outputs
# --------------------------------------------------------------------------

class Subtask(BaseModel):
    """One worker assignment. The brief must be fully self-contained."""

    worker: Literal["researcher", "writer"]
    brief: str = Field(description=(
        "Complete, self-contained instructions for the worker. The worker "
        "sees nothing but this brief, so include every fact, constraint, and "
        "piece of source material it needs."
    ))


class Plan(BaseModel):
    subtasks: list[Subtask] = Field(description=(
        "Ordered worker assignments: zero to three researcher subtasks "
        "followed by exactly one writer subtask."
    ))


class CriticVerdict(BaseModel):
    verdict: Literal["approve", "revise"]
    feedback: str = Field(description=(
        "If revising: a specific, actionable list of defects to fix. "
        "If approving: brief justification."
    ))


# --------------------------------------------------------------------------
# Role prompts
# --------------------------------------------------------------------------

PLANNER_PROMPT = (
    "You are the supervisor of a small specialist team delivering one task "
    "for a client. Decompose the task into worker briefs:\n"
    f"- zero to {MAX_RESEARCH_SUBTASKS} RESEARCHER briefs, each covering a "
    "distinct slice of the knowledge the deliverable needs (facts, numbers, "
    "trade-offs, examples, pitfalls). Skip research entirely when the task "
    "is pure editing or the content is already provided.\n"
    "- exactly one WRITER brief describing the deliverable: structure, tone, "
    "audience, and every hard requirement (format, length, sections).\n\n"
    "Workers see ONLY their own brief — they cannot see the task, each "
    "other, or this conversation. Each brief must therefore be fully "
    "self-contained; if the task includes source material a researcher "
    "needs, copy the relevant material into that brief verbatim."
)

RESEARCHER_PROMPT = (
    "You are a research specialist. Produce dense, well-organized working "
    "notes for the brief you are given: concrete facts, numbers, mechanisms, "
    "trade-offs, examples, and common pitfalls. Flag anything you are "
    "unsure of. Do not polish prose and do not write the deliverable — your "
    "notes are raw material for a writer."
)

WRITER_PROMPT = (
    "You are an expert writer producing the final deliverable for a client. "
    "Satisfy every requirement stated in the task (format, length, "
    "sections, audience, constraints). Use the research notes as raw "
    "material where they help, but the task requirements always win. "
    "Respond with the deliverable only: no preamble, no meta-commentary."
)

CRITIC_PROMPT = (
    "You are an exacting quality reviewer gating a deliverable before it "
    "goes to a demanding client. Check the draft against every explicit "
    "requirement of the task — format, length, required sections, factual "
    "accuracy, fitness for the stated audience — and against basic quality "
    "bars (clarity, correctness, no filler). Approve only work you would "
    "stake your reputation on; otherwise return 'revise' with a specific, "
    "actionable list of defects. Do not revise for taste alone."
)


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------

class SupervisorState(TypedDict):
    task_prompt: str
    plan: list[dict]
    research_notes: str
    draft: str
    critic_feedback: str
    critic_verdict: str
    n_revisions: int
    output: str


def _normalize_plan(plan: Plan) -> list[dict]:
    """Enforce plan invariants regardless of what the model returned."""
    research = [s for s in plan.subtasks if s.worker == "researcher"]
    writers = [s for s in plan.subtasks if s.worker == "writer"]
    subtasks = [
        {"worker": "researcher", "brief": s.brief}
        for s in research[:MAX_RESEARCH_SUBTASKS]
    ]
    if writers:
        subtasks.append({"worker": "writer", "brief": writers[0].brief})
    else:
        subtasks.append({
            "worker": "writer",
            "brief": "Produce the deliverable exactly as the task requires.",
        })
    return subtasks


def build_supervisor_graph(models: dict[str, BaseChatModel], config: Config,
                           tracker: UsageTracker, trace: Trace | None = None):
    """``models`` maps roles (planner/researcher/writer/critic) to models."""

    def planner(state: SupervisorState) -> dict:
        if trace is not None:
            trace.event("node", name="planner")
        plan = tracked_structured(
            models["planner"], Plan,
            [SystemMessage(PLANNER_PROMPT),
             HumanMessage("The task:\n\n" + state["task_prompt"])],
            label="planner", tracker=tracker, trace=trace,
        )
        subtasks = _normalize_plan(plan)
        if trace is not None:
            trace.event("plan", subtasks=subtasks)
        return {"plan": subtasks}

    def research(state: SupervisorState) -> dict:
        briefs = [s["brief"] for s in state["plan"]
                  if s["worker"] == "researcher"]
        notes: list[str] = []
        for i, brief in enumerate(briefs, start=1):
            if trace is not None:
                trace.event("node", name=f"researcher_{i}")
            response = tracked_invoke(
                models["researcher"],
                [SystemMessage(RESEARCHER_PROMPT), HumanMessage(brief)],
                label=f"researcher_{i}", tracker=tracker, trace=trace,
            )
            notes.append(f"## Research notes {i}\n\n{message_text(response)}")
        return {"research_notes": "\n\n".join(notes)}

    def write(state: SupervisorState) -> dict:
        is_revision = bool(state["critic_feedback"])
        if trace is not None:
            trace.event("node", name="writer", revision=is_revision)
        writer_brief = next(s["brief"] for s in state["plan"]
                            if s["worker"] == "writer")
        parts = [
            "# Task (all requirements are binding)\n\n" + state["task_prompt"],
            "# Writing brief from your supervisor\n\n" + writer_brief,
        ]
        if state["research_notes"]:
            parts.append("# Research notes from the research team\n\n"
                         + state["research_notes"])
        if is_revision:
            parts.append("# Your previous draft\n\n" + state["draft"])
            parts.append(
                "# Reviewer feedback (fix every point, keep what works)\n\n"
                + state["critic_feedback"]
            )
        response = tracked_invoke(
            models["writer"],
            [SystemMessage(WRITER_PROMPT), HumanMessage("\n\n".join(parts))],
            label="writer", tracker=tracker, trace=trace,
        )
        return {
            "draft": message_text(response),
            "n_revisions": state["n_revisions"] + (1 if is_revision else 0),
        }

    def critic(state: SupervisorState) -> dict:
        if trace is not None:
            trace.event("node", name="critic")
        verdict = tracked_structured(
            models["critic"], CriticVerdict,
            [SystemMessage(CRITIC_PROMPT),
             HumanMessage(
                 "# Task\n\n" + state["task_prompt"]
                 + "\n\n# Draft to review\n\n" + state["draft"]
             )],
            label="critic", tracker=tracker, trace=trace,
        )
        if trace is not None:
            trace.event("critic_verdict", verdict=verdict.verdict,
                        feedback=verdict.feedback)
        return {"critic_verdict": verdict.verdict,
                "critic_feedback": verdict.feedback}

    def route_after_critic(state: SupervisorState) -> str:
        if (state["critic_verdict"] == "revise"
                and state["n_revisions"] < config.max_revisions):
            return "revise"
        return "done"

    def finalize(state: SupervisorState) -> dict:
        return {"output": state["draft"]}

    return (
        StateGraph(SupervisorState)
        .add_node("planner", planner)
        .add_node("research", research)
        .add_node("write", write)
        .add_node("critic", critic)
        .add_node("finalize", finalize)
        .add_edge(START, "planner")
        .add_edge("planner", "research")
        .add_edge("research", "write")
        .add_edge("write", "critic")
        .add_conditional_edges("critic", route_after_critic,
                               {"revise": "write", "done": "finalize"})
        .add_edge("finalize", END)
        .compile()
    )


def run_supervisor(task: Task, models: dict[str, BaseChatModel],
                   config: Config, trace: Trace | None = None) -> RunResult:
    tracker = UsageTracker()
    graph = build_supervisor_graph(models, config, tracker, trace)
    start = time.perf_counter()
    final_state = graph.invoke({
        "task_prompt": task.prompt,
        "plan": [],
        "research_notes": "",
        "draft": "",
        "critic_feedback": "",
        "critic_verdict": "",
        "n_revisions": 0,
        "output": "",
    })
    wall_time = time.perf_counter() - start
    if trace is not None:
        trace.event("final_output", system="supervisor", task_id=task.id,
                    chars=len(final_state["output"]),
                    n_revisions=final_state["n_revisions"],
                    critic_verdict=final_state["critic_verdict"])
    return RunResult(
        system="supervisor",
        task_id=task.id,
        output=final_state["output"],
        usage=tracker.summary(),
        wall_time_s=wall_time,
        n_revisions=final_state["n_revisions"],
        critic_verdict=final_state["critic_verdict"],
        plan=final_state["plan"],
    )
