# multi-agent-system

Project #5 in the **my_ten_agentic_ai** series: does a supervisor-worker
multi-agent system actually beat a single agent on the same tasks — and at
what token/dollar/latency cost?

Two systems, both built in **LangGraph** on the same Claude model, run the
same 10 tasks:

```
Supervisor-worker                              Single-agent baseline

START ─▶ planner ─▶ research ─▶ write ─▶ critic ─▶ END      START ─▶ agent ─▶ END
              │          │        ▲         │
   structured │  isolated│        └─revise──┘ (approve /
   decompose  ▼  contexts▼           loop      max 2 revisions)
        worker briefs   notes
```

- **Planner** decomposes the task into self-contained worker briefs
  (structured output: 0–3 researcher briefs + exactly one writer brief).
- **Workers run with isolated contexts** — no worker sees another worker's
  conversation. Researchers see *only* their brief; the writer sees the task,
  its brief, and the compiled research notes.
- **Critic** gates the final output: approve, or revise with actionable
  feedback fed back to the writer (capped at 2 revisions).
- **Baseline** is one competent model call with an equally serious prompt —
  the comparison isolates architecture, not prompt effort.

Both are measured on **output quality** (LLM-judged), **tokens**, **cost**,
and **wall-clock time**, rendered into `comparison_report.md`.

## The 10 tasks

Self-contained (no web/tool access needed; source material is embedded in the
prompt where required), spread across categories where decomposition might
help and where it might not: technical explainer, comparative analysis,
design doc, summarization, planning, persuasive memo, tutorial, data
analysis, API documentation, editing. Each task carries a judging rubric —
see [multi_agent_system/tasks.py](multi_agent_system/tasks.py).

## How quality is judged

- **Blind pairwise** — the judge sees the task and two anonymized responses
  (A/B), queried in **both orderings**; a system scores a win only when it
  wins both orderings, otherwise the task is a tie (position-bias control).
- **Rubric scoring** — each output is independently scored 1–10 on every
  criterion of the task's rubric.
- The internal critic never sees the judging rubric; judge tokens/cost are
  tracked separately and never counted against a system.

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run it

**Offline demo** (no API key — canned model responses exercise the entire
pipeline and produce a sample report):

```bash
.venv/bin/python examples/offline_demo.py
# → results/offline_demo/comparison_report.md
```

**Live comparison** (needs `ANTHROPIC_API_KEY`; defaults to
`claude-opus-4-8` for both systems and the judge, override with
`MAS_MODEL` / `MAS_JUDGE_MODEL` or `--model`):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
.venv/bin/python run_comparison.py                 # both systems x 10 tasks
.venv/bin/python judge_and_report.py results/<run_id>
# → results/<run_id>/comparison_report.md
```

Useful flags: `--tasks t01_tls_explainer,t04_press_release_brief` to run a
subset, `--offline` on either script for keyless runs,
`--report-only` to re-render a report from saved judgments.

## What a run leaves on disk

```
results/<run_id>/
  config.json                    # model, tasks, revision cap
  results.json                   # per-task metric index
  baseline/<task>.json           # full RunResult (output, usage, timing)
  supervisor/<task>.json         #   + plan, revisions, critic verdict
  outputs/<system>__<task>.md    # just the deliverable text
  traces/<system>__<task>.jsonl  # every node entry, LLM call, verdict
  judgments.json                 # pairwise + rubric judgments, judge usage
  comparison_report.md           # the final report
```

## Tests (offline, no API key)

```bash
.venv/bin/python -m pytest
```

48 tests cover the scripted-model layer, cost math, both graphs (including
the critic revision loop, its cap, and worker context isolation), the
runner's persistence, the judge's position-bias control and blindness, and
report rendering.

## Project structure

```
multi_agent_system/
  config.py      # models, revision cap, env plumbing
  llm.py         # ChatAnthropic factory, ScriptedChatModel, tracked calls
  metrics.py     # per-call usage capture, pricing table, cost math
  tracing.py     # per-run JSONL traces
  tasks.py       # the 10-task suite with rubrics
  results.py     # RunResult shared by both systems
  baseline.py    # single-agent graph
  supervisor.py  # planner / researcher / writer / critic graph
  runner.py      # run both systems over tasks, persist everything
  judge.py       # blind pairwise + rubric judging
  report.py      # comparison_report.md renderer
run_comparison.py      # CLI: run both systems
judge_and_report.py    # CLI: judge a run + render the report
examples/offline_demo.py
```
