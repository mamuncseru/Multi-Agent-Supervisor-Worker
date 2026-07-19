"""LLM-judged output quality.

Two measurements per task:

* **Blind pairwise** — the judge sees the task and two anonymized responses
  ("A"/"B", never system names) and picks a winner. Judged twice with the
  orders swapped; a system only scores a win when it wins *both* orderings,
  otherwise the task is a tie. This cancels position bias.
* **Rubric scoring** — each output is scored 1-10 against every criterion of
  the task's rubric, independently of the other output.

Judge usage/cost is tracked separately and never counted against a system.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .llm import ScriptedChatModel, tracked_structured
from .metrics import UsageTracker
from .runner import load_results
from .tasks import Task
from .tracing import Trace


class PairwiseVerdict(BaseModel):
    winner: Literal["A", "B", "tie"]
    reasoning: str


class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(ge=1, le=10)
    justification: str


class RubricScores(BaseModel):
    scores: list[CriterionScore]


PAIRWISE_PROMPT = (
    "You are an impartial expert judge. Two anonymous responses to the same "
    "task are labeled A and B. Decide which better satisfies the task as "
    "written: every explicit requirement (format, length, sections, "
    "audience), factual accuracy, and usefulness to the stated reader. "
    "Ignore response length and style flourishes except where the task asks "
    "for them. Declare 'tie' only if the responses are genuinely "
    "indistinguishable in quality."
)

RUBRIC_PROMPT = (
    "You are an impartial expert grader. Score the response against each "
    "listed criterion on a 1-10 scale (1 = fails entirely, 5 = adequate, "
    "8 = strong professional work, 10 = flawless). Judge each criterion "
    "independently and justify each score in one sentence. Be calibrated: "
    "reserve 9-10 for work with no identifiable defect on that criterion."
)


@dataclass
class TaskJudgment:
    task_id: str
    pairwise_winner: str  # "baseline" | "supervisor" | "tie"
    pairwise_details: list[dict[str, Any]] = field(default_factory=list)
    rubric_scores: dict[str, dict[str, Any]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "pairwise_winner": self.pairwise_winner,
            "pairwise_details": self.pairwise_details,
            "rubric_scores": self.rubric_scores,
        }


def _judge_pairwise_once(task: Task, output_a: str, output_b: str,
                         model: BaseChatModel, tracker: UsageTracker,
                         trace: Trace | None, label: str) -> PairwiseVerdict:
    prompt = (
        "# Task\n\n" + task.prompt
        + "\n\n# Response A\n\n" + output_a
        + "\n\n# Response B\n\n" + output_b
        + "\n\nWhich response better satisfies the task?"
    )
    return tracked_structured(
        model, PairwiseVerdict,
        [SystemMessage(PAIRWISE_PROMPT), HumanMessage(prompt)],
        label=label, tracker=tracker, trace=trace,
    )


def _judge_rubric(task: Task, output: str, model: BaseChatModel,
                  tracker: UsageTracker, trace: Trace | None,
                  label: str) -> dict[str, Any]:
    criteria = "\n".join(f"{i}. {c}" for i, c in enumerate(task.rubric, 1))
    prompt = (
        "# Task\n\n" + task.prompt
        + "\n\n# Criteria\n\n" + criteria
        + "\n\n# Response to grade\n\n" + output
    )
    result = tracked_structured(
        model, RubricScores,
        [SystemMessage(RUBRIC_PROMPT), HumanMessage(prompt)],
        label=label, tracker=tracker, trace=trace,
    )
    scores = [s.model_dump() for s in result.scores]
    mean = round(sum(s["score"] for s in scores) / len(scores), 2) if scores else 0.0
    return {"per_criterion": scores, "mean": mean}


def judge_task(task: Task, outputs: dict[str, str], model: BaseChatModel,
               tracker: UsageTracker, trace: Trace | None = None) -> TaskJudgment:
    """``outputs`` maps 'baseline'/'supervisor' to their output text."""
    # Ordering 1: A=baseline, B=supervisor. Ordering 2: swapped.
    orderings = [("baseline", "supervisor"), ("supervisor", "baseline")]
    details: list[dict[str, Any]] = []
    winners: list[str] = []
    for i, (sys_a, sys_b) in enumerate(orderings, start=1):
        verdict = _judge_pairwise_once(
            task, outputs[sys_a], outputs[sys_b], model, tracker, trace,
            label=f"judge_pairwise_{i}",
        )
        winner_system = ("tie" if verdict.winner == "tie"
                        else {"A": sys_a, "B": sys_b}[verdict.winner])
        winners.append(winner_system)
        details.append({"ordering": {"A": sys_a, "B": sys_b},
                        "raw_winner": verdict.winner,
                        "winner_system": winner_system,
                        "reasoning": verdict.reasoning})

    pairwise_winner = winners[0] if winners[0] == winners[1] else "tie"

    rubric_scores = {
        system: _judge_rubric(task, outputs[system], model, tracker, trace,
                              label=f"judge_rubric_{system}")
        for system in ("baseline", "supervisor")
    }

    judgment = TaskJudgment(
        task_id=task.id,
        pairwise_winner=pairwise_winner,
        pairwise_details=details,
        rubric_scores=rubric_scores,
    )
    if trace is not None:
        trace.event("judgment", **judgment.as_dict())
    return judgment


def judge_run(run_dir: Path, tasks: list[Task], model: BaseChatModel,
              log=print) -> tuple[list[TaskJudgment], dict[str, Any]]:
    """Judge every task of a persisted comparison run; write judgments.json."""
    results = load_results(run_dir)
    tracker = UsageTracker()
    trace = Trace(run_dir / "traces" / "judge.jsonl")

    judgments: list[TaskJudgment] = []
    for task in tasks:
        if (task.id not in results["baseline"]
                or task.id not in results["supervisor"]):
            log(f"[{task.id}] skipping: missing outputs")
            continue
        log(f"[{task.id}] judging ...")
        outputs = {system: results[system][task.id].output
                   for system in ("baseline", "supervisor")}
        judgment = judge_task(task, outputs, model, tracker, trace)
        log(f"[{task.id}] pairwise winner: {judgment.pairwise_winner}, "
            f"rubric means: "
            f"b={judgment.rubric_scores['baseline']['mean']} "
            f"s={judgment.rubric_scores['supervisor']['mean']}")
        judgments.append(judgment)

    judge_usage = tracker.summary()
    (run_dir / "judgments.json").write_text(json.dumps({
        "judgments": [j.as_dict() for j in judgments],
        "judge_usage": judge_usage,
    }, indent=2, ensure_ascii=False))
    return judgments, judge_usage


def load_judgments(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "judgments.json").read_text())


def offline_judge_model(tasks: list[Task]) -> ScriptedChatModel:
    """Deterministic scripted judge matching judge_task's call order.

    Per task: pairwise x2 (supervisor wins both orderings), then rubric for
    baseline (7s) and supervisor (8s).
    """
    script: list[Any] = []
    for task in tasks:
        script.append({"winner": "B", "reasoning": "[offline] B more complete"})
        script.append({"winner": "A", "reasoning": "[offline] A more complete"})
        for score in (7, 8):
            script.append({"scores": [
                {"criterion": c, "score": score,
                 "justification": "[offline] canned score"}
                for c in task.rubric
            ]})
    return ScriptedChatModel(script=script)
