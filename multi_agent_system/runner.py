"""Experiment runner: both systems over a set of tasks, persisted to disk.

Layout of one run directory::

    results/<run_id>/
      config.json
      results.json                   # index with per-run metric summaries
      baseline/<task_id>.json        # full RunResult dicts
      supervisor/<task_id>.json
      outputs/<system>__<task_id>.md # just the output text, for reading
      traces/<system>__<task_id>.jsonl
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langchain_core.language_models import BaseChatModel

from .baseline import run_baseline
from .config import Config
from .llm import ScriptedChatModel, make_chat_model
from .results import RunResult
from .supervisor import run_supervisor
from .tasks import Task
from .tracing import Trace

SYSTEMS = ("baseline", "supervisor")
SUPERVISOR_ROLES = ("planner", "researcher", "writer", "critic")


class ModelProvider(Protocol):
    def models_for(self, task: Task, system: str) -> dict[str, BaseChatModel]:
        """Fresh role->model mapping for one system run on one task."""


class LiveModelProvider:
    """All roles share one ChatAnthropic instance (stateless client)."""

    def __init__(self, config: Config):
        self._model = make_chat_model(config)

    def models_for(self, task: Task, system: str) -> dict[str, BaseChatModel]:
        if system == "baseline":
            return {"baseline": self._model}
        return {role: self._model for role in SUPERVISOR_ROLES}


class OfflineModelProvider:
    """Deterministic canned responses so the full pipeline runs keyless."""

    def models_for(self, task: Task, system: str) -> dict[str, BaseChatModel]:
        if system == "baseline":
            script = [
                f"[offline baseline deliverable for {task.id}]\n\n"
                f"A single-pass answer to: {task.title}."
            ]
            return {"baseline": ScriptedChatModel(script=script)}
        script = [
            {"subtasks": [
                {"worker": "researcher",
                 "brief": f"Gather the key facts needed for: {task.title}."},
                {"worker": "writer",
                 "brief": f"Produce the deliverable for: {task.title}."},
            ]},
            f"[offline research notes for {task.id}]",
            f"[offline supervisor deliverable for {task.id}]\n\n"
            f"A planned, researched, critic-gated answer to: {task.title}.",
            {"verdict": "approve", "feedback": "meets the requirements"},
        ]
        model = ScriptedChatModel(script=script)
        return {role: model for role in SUPERVISOR_ROLES}


@dataclass
class ComparisonRun:
    run_dir: Path
    # results[system][task_id] -> RunResult
    results: dict[str, dict[str, RunResult]]


def _run_one(task: Task, system: str, provider: ModelProvider,
             config: Config, run_dir: Path) -> RunResult:
    trace = Trace(run_dir / "traces" / f"{system}__{task.id}.jsonl")
    models = provider.models_for(task, system)
    if system == "baseline":
        result = run_baseline(task, models["baseline"], trace=trace)
    else:
        result = run_supervisor(task, models, config, trace=trace)

    system_dir = run_dir / system
    system_dir.mkdir(parents=True, exist_ok=True)
    (system_dir / f"{task.id}.json").write_text(
        json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    outputs_dir = run_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / f"{system}__{task.id}.md").write_text(result.output)
    return result


def run_comparison(tasks: list[Task], config: Config, provider: ModelProvider,
                   results_dir: Path | None = None,
                   run_id: str | None = None,
                   log=print) -> ComparisonRun:
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    run_dir = (results_dir or config.results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id,
        "model": config.model,
        "judge_model": config.judge_model,
        "max_revisions": config.max_revisions,
        "provider": type(provider).__name__,
        "task_ids": [t.id for t in tasks],
    }, indent=2))

    results: dict[str, dict[str, RunResult]] = {s: {} for s in SYSTEMS}
    for task in tasks:
        for system in SYSTEMS:
            log(f"[{task.id}] running {system} ...")
            result = _run_one(task, system, provider, config, run_dir)
            results[system][task.id] = result
            log(f"[{task.id}] {system}: {result.usage['total_tokens']} tok, "
                f"${result.usage['cost_usd']:.4f}, "
                f"{result.wall_time_s:.1f}s")

    index = {
        system: {
            task_id: {
                "wall_time_s": round(r.wall_time_s, 3),
                "input_tokens": r.usage["input_tokens"],
                "output_tokens": r.usage["output_tokens"],
                "total_tokens": r.usage["total_tokens"],
                "cost_usd": r.usage["cost_usd"],
                "n_llm_calls": r.usage["n_llm_calls"],
                "n_revisions": r.n_revisions,
                "critic_verdict": r.critic_verdict,
            }
            for task_id, r in per_task.items()
        }
        for system, per_task in results.items()
    }
    (run_dir / "results.json").write_text(json.dumps(index, indent=2))
    return ComparisonRun(run_dir=run_dir, results=results)


def load_results(run_dir: Path) -> dict[str, dict[str, RunResult]]:
    """Rehydrate RunResults from a run directory (for judging/reporting)."""
    results: dict[str, dict[str, RunResult]] = {}
    for system in SYSTEMS:
        results[system] = {}
        system_dir = run_dir / system
        if not system_dir.is_dir():
            continue
        for path in sorted(system_dir.glob("*.json")):
            data = json.loads(path.read_text())
            results[system][data["task_id"]] = RunResult(**data)
    return results
