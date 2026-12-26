# Tutorials

Four hands-on walkthroughs that mirror the architecture of the project. Every
snippet runs completely **offline** on CPU using the repository's `.venv`—no
API key required.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Inspect the 10-task suite](task-suite.md) | Task schema, embedded source material, and the 5-criterion rubrics | 5 min |
| 02 | [Run both LangGraph systems offline](run-graphs.md) | Running `run_baseline` and `run_supervisor` with `OfflineModelProvider` | 10 min |
| 03 | [Context isolation and critic revisions](isolation-and-critic.md) | Verifying what each role sees and triggering a critic-driven rewrite | 15 min |
| 04 | [Blind judging and report generation](judge-and-report.md) | Position-bias cancellation, cost math, and rendering `comparison_report.md` | 15 min |

All snippets assume you are in the repository root and using the project
virtual environment (`.venv/bin/python`).
