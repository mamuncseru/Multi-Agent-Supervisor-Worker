#!/usr/bin/env python
"""End-to-end offline demo: run both systems on all 10 tasks with canned
model responses, judge with the scripted judge, and render the report.

No API key needed:  .venv/bin/python examples/offline_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import judge_and_report
import run_comparison

RUN_ID = "offline_demo"


def main() -> int:
    rc = run_comparison.main(["--offline", "--run-id", RUN_ID])
    if rc != 0:
        return rc
    return judge_and_report.main([f"results/{RUN_ID}", "--offline"])


if __name__ == "__main__":
    raise SystemExit(main())
