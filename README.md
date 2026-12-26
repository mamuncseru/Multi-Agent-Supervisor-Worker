# Multi-Agent Supervisor-Worker

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-e11d48)](https://mamuncseru.github.io/Multi-Agent-Supervisor-Worker/)
![Status](https://img.shields.io/badge/status-complete-22c55e)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)

Project #5 in the **my_ten_agentic_ai** series: a **LangGraph**
supervisor-worker multi-agent system (planner, isolated researcher and writer
workers, and a critic revision gate) compared head-to-head against a
single-agent baseline on 10 self-contained tasks—measured on blind-judged
quality, tokens, dollar cost, and wall-clock latency.

📖 **Documentation:** <https://mamuncseru.github.io/Multi-Agent-Supervisor-Worker/>

## The question

> Does a supervisor-worker multi-agent system actually beat a single agent on
> the same tasks—and at what token, dollar, and latency cost?

Two systems, both built in **LangGraph** on the same Claude model, run the same
10 tasks:

```text
Supervisor-worker                                        Single-agent baseline

START ─▶ planner ─▶ research ─▶ write ─▶ critic ─▶ END   START ─▶ agent ─▶ END
              │          │        ▲         │
   structured │  isolated│        └─revise──┘ (approve /
   decompose  ▼  contexts▼           loop      max 2 revisions)
        worker briefs   notes
```

- **Planner** decomposes the task into self-contained worker briefs
  (structured output: 0–3 researcher briefs + exactly 1 writer brief).
- **Workers run with isolated contexts** — no worker sees another worker's
  conversation. Researchers see *only* their brief; the writer sees the task,
  its brief, and the compiled research notes.
- **Critic** gates the final output: `approve`, or `revise` with actionable
  feedback fed back to the writer (capped at `max_revisions = 2`).
- **Baseline** is one competent model call with an equally serious prompt—the
  comparison isolates architecture, not prompt effort.

## Offline demo headline

No live Anthropic API run is committed in the repository (`results/` is
gitignored). The table below is produced by `examples/offline_demo.py` using
**canned scripted responses** to verify the end-to-end pipeline and accounting
(not real model quality):

| Metric | Baseline | Supervisor | Supervisor / Baseline |
| --- | ---: | ---: | ---: |
| Blind pairwise wins | 0 | 10 | 0 ties |
| Mean rubric score (1–10) | 7.00 | 8.00 | 1.14x |
| Total tokens | 2,737 | 11,545 | 4.22x |
| Total cost (USD) | \$0.0000 | \$0.0000 | — |
| Total wall-clock (s) | 0.0 | 0.0 | 2.73x |
| LLM calls | 10 | 40 | 4.00x |
| Critic-triggered revisions | — | 0 | |

Judging overhead (excluded from system totals): 17,618 tokens, \$0.0000 across
40 judge calls. To generate real numbers with Claude, run the live CLI with
`ANTHROPIC_API_KEY` set; see
[Results](https://mamuncseru.github.io/Multi-Agent-Supervisor-Worker/results/)
and the [Live Run Guide](https://mamuncseru.github.io/Multi-Agent-Supervisor-Worker/guides/live-run/).

## Quick start

```bash
git clone https://github.com/mamuncseru/Multi-Agent-Supervisor-Worker.git
cd Multi-Agent-Supervisor-Worker
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest                  # 48 offline tests, no API key
.venv/bin/python examples/offline_demo.py   # → results/offline_demo/comparison_report.md
```

**Live comparison** (requires `ANTHROPIC_API_KEY`; defaults to
`claude-opus-4-8` for both systems and the judge, override with `MAS_MODEL`,
`MAS_JUDGE_MODEL`, or `--model`):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
.venv/bin/python run_comparison.py                 # both systems x 10 tasks
.venv/bin/python judge_and_report.py results/<run_id>
# → results/<run_id>/comparison_report.md
```

Useful flags: `--tasks t01_tls_explainer,t04_press_release_brief` to run a
subset, `--offline` on either script for keyless runs, and `--report-only` to
re-render a report from saved `judgments.json`.

## How the comparison is kept honest

| Control | Enforced by |
| --- | --- |
| **Same model & serious baseline prompt** | `Config.model` shared by both systems; `BASELINE_SYSTEM_PROMPT` demands full rubric-grade rigor |
| **Self-contained 10-task suite** | `multi_agent_system/tasks.py` embeds all source material (no web/tool access) across 10 categories |
| **Worker context isolation** | `supervisor.py` passes explicit artifacts only; verified by `tests/test_supervisor.py::test_context_isolation` |
| **Blind, position-bias-controlled judge** | `judge.py` anonymizes A/B and queries both orderings; wins require both; verified by `tests/test_judge.py` |
| **Rubric isolation & separate judge billing** | Internal critic never sees `task.rubric`; judge tokens/cost logged in `judge_usage`, never billed to either system |

## Status

| Phase | What | State |
| --- | --- | --- |
| 0 | Scaffold, `.venv`, LangGraph + Anthropic deps, smoke tests | ✅ Done |
| 1 | Model & metrics layer (`ChatAnthropic`, `ScriptedChatModel`, pricing, JSONL traces) | ✅ Done |
| 2 | 10-task self-contained evaluation suite with per-task rubrics | ✅ Done |
| 3 | Single-agent baseline LangGraph graph + shared `RunResult` | ✅ Done |
| 4 | Supervisor-worker graph (planner, isolated workers, capped critic loop) | ✅ Done |
| 5 | Experiment runner + `run_comparison.py` CLI + per-run persistence | ✅ Done |
| 6 | Blind pairwise (both orderings) + rubric LLM judge | ✅ Done |
| 7 | Markdown comparison report, `judge_and_report.py` CLI, offline demo | ✅ Done |

The full phase plan is in [ROADMAP.md](ROADMAP.md).

## Layout

```text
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
run_comparison.py        # CLI: run both systems
judge_and_report.py      # CLI: judge a run + render the report
examples/offline_demo.py # end-to-end keyless demo
tests/                   # 48 offline pytest tests
docs/                    # MkDocs Material documentation site
```

## What a run leaves on disk

```text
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

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
