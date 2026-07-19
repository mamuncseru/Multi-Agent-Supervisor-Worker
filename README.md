# multi-agent-system

Project #5 in the **my_ten_agentic_ai** series: does a supervisor-worker
multi-agent system actually beat a single agent on the same tasks — and at
what cost?

Two systems, built in **LangGraph**, run the same 10 tasks:

1. **Supervisor-worker** — a planner decomposes the task and dispatches to
   specialist workers (researcher, writer) that each run with an **isolated
   context**; a critic gates the final output with an approve/revise loop.
2. **Single-agent baseline** — one model call with the same task prompt.

Both are measured on output quality (LLM-judged, blind pairwise + rubric),
total tokens, dollar cost, and wall-clock time, and the results are rendered
into a comparison report.

Status: under construction — see [ROADMAP.md](ROADMAP.md) for the phase plan.

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Tests (offline, no API key)

```bash
.venv/bin/python -m pytest
```
