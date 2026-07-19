"""Run configuration shared by both systems and the judge."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "claude-opus-4-8"


@dataclass
class Config:
    """Knobs for a comparison run.

    ``model`` is used by both systems so the comparison isolates the
    architecture, not the model. The judge uses ``judge_model``.
    """

    model: str = DEFAULT_MODEL
    judge_model: str = DEFAULT_MODEL
    max_tokens: int = 4096
    max_revisions: int = 2
    results_dir: Path = field(default_factory=lambda: Path("results"))

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            model=os.environ.get("MAS_MODEL", DEFAULT_MODEL),
            judge_model=os.environ.get("MAS_JUDGE_MODEL", DEFAULT_MODEL),
        )


def live_api_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
