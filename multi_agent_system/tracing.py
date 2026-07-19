"""Per-run JSONL trace: every node entry, LLM call, and verdict on disk."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Trace:
    """Append-only JSONL event log. ``path=None`` makes it a no-op collector."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.events: list[dict[str, Any]] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def event(self, event_type: str, **data: Any) -> None:
        record = {"ts": round(time.time(), 3), "type": event_type, **data}
        self.events.append(record)
        if self.path is not None:
            with self.path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]
