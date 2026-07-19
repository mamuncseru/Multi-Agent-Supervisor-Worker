"""Shared result type produced by both systems for one task run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunResult:
    system: str  # "baseline" | "supervisor"
    task_id: str
    output: str
    usage: dict[str, Any]  # UsageTracker.summary()
    wall_time_s: float
    n_revisions: int = 0  # critic-triggered rewrites (supervisor only)
    critic_verdict: str = ""  # final critic verdict (supervisor only)
    plan: list[dict[str, Any]] = field(default_factory=list)  # supervisor only

    def as_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "task_id": self.task_id,
            "output": self.output,
            "usage": self.usage,
            "wall_time_s": round(self.wall_time_s, 3),
            "n_revisions": self.n_revisions,
            "critic_verdict": self.critic_verdict,
            "plan": self.plan,
        }
