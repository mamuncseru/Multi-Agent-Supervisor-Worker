# Getting Started

This page takes you from a fresh clone to a full 10-task comparison report in
two minutes. The test suite and offline demo need no API key and run on CPU.

---

## Requirements

- **Python 3.11 or later** (uses `python3.11 -m venv .venv`).
- Dependencies in `requirements.txt`: `langgraph>=1.2,<2`,
  `langchain-anthropic>=1.4,<2`, `langchain-core>=1.4,<2`,
  `anthropic>=0.117`, and `pytest>=9`.
- `ANTHROPIC_API_KEY` only when you want to run a live comparison against
  Claude.

## Install

```bash
git clone https://github.com/mamuncseru/Multi-Agent-Supervisor-Worker.git
cd Multi-Agent-Supervisor-Worker

python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

There is no separate package installation step; running commands from the
repository root resolves `multi_agent_system` directly.

---

## Step 1: Run the offline test suite

```bash
.venv/bin/python -m pytest -q
```

You should see **48 passed**. The test suite exercises the entire stack using
`ScriptedChatModel` (zero network calls):

- `tests/test_llm_metrics.py` — scripted invokes, structured outputs, synthetic
  usage metadata, pricing lookup, cache-token cost math, and JSONL traces.
- `tests/test_tasks.py` — all 10 tasks, categories, embedded source material,
  and per-task rubrics.
- `tests/test_baseline.py` — single-agent LangGraph graph and `RunResult`
  serialization.
- `tests/test_supervisor.py` — happy path, critic revision loop,
  `max_revisions` cap, writer-only plans, worker context isolation, and plan
  normalization.
- `tests/test_runner.py` — experiment runner persistence, `load_results`, and
  CLI error handling when `ANTHROPIC_API_KEY` is absent.
- `tests/test_judge.py` — blind pairwise prompting, swapped-order position-bias
  cancellation, and rubric mean calculation.
- `tests/test_report.py` — aggregation math and markdown report rendering.

## Step 2: Run the end-to-end offline demo

```bash
.venv/bin/python examples/offline_demo.py
```

This runs both LangGraph systems over all 10 tasks using `OfflineModelProvider`,
judges the outputs with `offline_judge_model`, writes all artifacts to
`results/offline_demo/`, and prints the headline report:

```text
# Supervisor-worker vs single-agent — comparison report

- **Run:** `offline_demo` *(offline demo — canned model responses; numbers illustrate the pipeline, not real model behavior)*
- **Model (both systems):** `claude-opus-4-8` — **Judge model:** `claude-opus-4-8`
- **Tasks:** 10 — **Judged:** 10 — **Max critic revisions:** 2

## Headline

| Metric | Baseline | Supervisor | Supervisor / Baseline |
|---|---:|---:|---:|
| Blind pairwise wins | 0 | 10 | 0 ties |
| Mean rubric score (1-10) | 7.00 | 8.00 | 1.14x |
| Total tokens | 2,737 | 11,545 | 4.22x |
| Total cost (USD) | $0.0000 | $0.0000 | — |
| Total wall-clock (s) | 0.0 | 0.0 | 2.73x |
| LLM calls | 10 | 40 | 4.00x |
| Critic-triggered revisions | — | 0 | |

Judging overhead (not counted above): 17,618 tokens, $0.0000 across 40 judge calls.
```

Open `results/offline_demo/comparison_report.md` to inspect the full per-task
breakdown.

## Step 3: Run a subset of tasks

Both CLIs accept `--offline` and `run_comparison.py` accepts `--tasks` for fast
spot-checks:

```bash
.venv/bin/python run_comparison.py --offline \
  --tasks t01_tls_explainer,t04_press_release_brief \
  --run-id quick_check

.venv/bin/python judge_and_report.py results/quick_check --offline
```

To re-render the markdown report after inspecting `judgments.json` without
re-running the judge:

```bash
.venv/bin/python judge_and_report.py results/quick_check --report-only
```

---

## What next

- Follow the full pipeline architecture in the [End-to-End Guide](end-to-end.md).
- Walk through the interactive [Tutorials](tutorials/index.md) on CPU.
- Ready to run against Claude? See [Running a live Claude comparison](guides/live-run.md).
