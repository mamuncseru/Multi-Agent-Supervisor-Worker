#!/usr/bin/env python
"""Judge a persisted comparison run and render the markdown report.

Live judge (needs ANTHROPIC_API_KEY):  python judge_and_report.py results/<run_id>
Offline scripted judge:                python judge_and_report.py results/<run_id> --offline
Re-render the report only:             python judge_and_report.py results/<run_id> --report-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from multi_agent_system.config import Config, live_api_available
from multi_agent_system.judge import judge_run, offline_judge_model
from multi_agent_system.llm import make_chat_model
from multi_agent_system.report import write_report
from multi_agent_system.tasks import get_task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--offline", action="store_true",
                        help="use the deterministic scripted judge")
    parser.add_argument("--report-only", action="store_true",
                        help="skip judging; re-render from judgments.json")
    args = parser.parse_args(argv)

    if not (args.run_dir / "config.json").is_file():
        print(f"{args.run_dir} is not a comparison run directory",
              file=sys.stderr)
        return 1
    run_config = json.loads((args.run_dir / "config.json").read_text())
    tasks = [get_task(task_id) for task_id in run_config["task_ids"]]

    if not args.report_only:
        if args.offline:
            model = offline_judge_model(tasks)
        elif live_api_available():
            config = Config.from_env()
            model = make_chat_model(config, model=config.judge_model)
        else:
            print("ANTHROPIC_API_KEY is not set. Export a key for live "
                  "judging, or pass --offline.", file=sys.stderr)
            return 1
        judge_run(args.run_dir, tasks, model)
    elif not (args.run_dir / "judgments.json").is_file():
        print("no judgments.json yet — run without --report-only first",
              file=sys.stderr)
        return 1

    path = write_report(args.run_dir)
    print(f"\nReport written to {path}\n")
    # Show the headline so the terminal run ends with the answer.
    text = path.read_text()
    headline = text.split("## Per-task", 1)[0]
    print(headline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
