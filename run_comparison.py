#!/usr/bin/env python
"""Run the supervisor-vs-baseline comparison over the task suite.

Live (needs ANTHROPIC_API_KEY):   python run_comparison.py
Offline smoke run (no key):       python run_comparison.py --offline
Subset of tasks:                  python run_comparison.py --tasks t01_tls_explainer,t04_press_release_brief
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from multi_agent_system.config import Config, live_api_available
from multi_agent_system.runner import (
    LiveModelProvider,
    OfflineModelProvider,
    run_comparison,
)
from multi_agent_system.tasks import TASKS, get_task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="use canned model responses (no API key needed)")
    parser.add_argument("--tasks", default="",
                        help="comma-separated task ids (default: all 10)")
    parser.add_argument("--model", default=None,
                        help="override the model id for both systems")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    config = Config.from_env()
    if args.model:
        config.model = args.model

    tasks = ([get_task(t.strip()) for t in args.tasks.split(",") if t.strip()]
             if args.tasks else list(TASKS))

    if args.offline:
        provider = OfflineModelProvider()
    elif live_api_available():
        provider = LiveModelProvider(config)
    else:
        print("ANTHROPIC_API_KEY is not set. Export a key for a live run, "
              "or pass --offline for a keyless smoke run.", file=sys.stderr)
        return 1

    run = run_comparison(tasks, config, provider,
                         results_dir=args.results_dir, run_id=args.run_id)
    print(f"\nDone. Results in {run.run_dir}")
    print("Next: python judge_and_report.py " + str(run.run_dir)
          + (" --offline" if args.offline else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
