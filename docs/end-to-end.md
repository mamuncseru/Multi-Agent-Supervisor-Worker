# End-to-End Guide

A comparison run is a two-stage CLI pipeline: first execute both LangGraph
systems across the task suite and persist every artifact; second judge the
saved outputs and render `comparison_report.md`. Both stages work identically
in `--offline` mode (scripted models) and live mode (`ChatAnthropic`).

```mermaid
flowchart LR
  T["10-Task Suite<br/>tasks.py"] --> R["run_comparison.py<br/>runner.py"]
  R --> B["Baseline Graph<br/>baseline.py"]
  R --> S["Supervisor Graph<br/>supervisor.py"]
  B --> D["results/&lt;run_id&gt;/<br/>results.json, outputs/, traces/"]
  S --> D
  D --> J["judge_and_report.py<br/>judge.py"]
  J --> JOut["judgments.json<br/>traces/judge.jsonl"]
  JOut --> Rep["report.py<br/>comparison_report.md"]
```

| Stage | Entry point | Core module | Persisted outputs | Needs |
| --- | --- | --- | --- | --- |
| 1. System execution | `run_comparison.py` | `runner.py`, `baseline.py`, `supervisor.py` | `config.json`, `results.json`, `{baseline,supervisor}/<task>.json`, `outputs/*.md`, `traces/*.jsonl` | `--offline`: CPU; live: `ANTHROPIC_API_KEY` |
| 2. Blind + rubric judging | `judge_and_report.py` | `judge.py` | `judgments.json`, `traces/judge.jsonl` | `--offline`: CPU; live: `ANTHROPIC_API_KEY` |
| 3. Report rendering | `judge_and_report.py --report-only` | `report.py` | `comparison_report.md` | CPU only (reads saved JSON) |
| Keyless demo | `examples/offline_demo.py` | Chains stages 1–3 with `--offline` | `results/offline_demo/**` | CPU only |

---

## Stage 1: Execute both systems

```bash
# Offline (scripted responses, zero API cost)
.venv/bin/python run_comparison.py --offline --run-id demo_run

# Live (requires ANTHROPIC_API_KEY)
export ANTHROPIC_API_KEY=sk-ant-...
.venv/bin/python run_comparison.py
```

`run_comparison.py` loads `Config.from_env()` (default model `claude-opus-4-8`,
`max_tokens=4096`, `max_revisions=2`) and runs each task sequentially through:

1. **Baseline (`baseline.py`)** — a one-node LangGraph graph
   (`START → agent → END`) invoked with `BASELINE_SYSTEM_PROMPT` and
   `task.prompt`.
2. **Supervisor (`supervisor.py`)** — a five-node LangGraph graph:

```mermaid
flowchart LR
  Start(("START")) --> Planner["planner<br/>(structured Plan)"]
  Planner --> Research["research<br/>(0–3 isolated researchers)"]
  Research --> Write["write<br/>(task + brief + notes)"]
  Write --> Critic["critic<br/>(structured CriticVerdict)"]
  Critic -- "revise &amp;&amp; n_revisions &lt; max_revisions" --> Write
  Critic -- "approve or cap reached" --> Finalize["finalize"]
  Finalize --> End(("END"))
```

Every LLM call goes through `tracked_invoke` or `tracked_structured` in
`multi_agent_system/llm.py`, which records wall duration, input/output/cache
token counts, and USD cost in a per-run `UsageTracker` and appends an
`llm_call` event to `traces/<system>__<task>.jsonl`.

### CLI options for `run_comparison.py`

| Flag | Default | Purpose |
| --- | --- | --- |
| `--offline` | off | Use `OfflineModelProvider` (`ScriptedChatModel`) instead of `ChatAnthropic` |
| `--tasks` | all 10 | Comma-separated task IDs, e.g. `t01_tls_explainer,t08_metrics_analysis` |
| `--model` | `MAS_MODEL` or `claude-opus-4-8` | Override the model used by **both** systems |
| `--run-id` | `YYYYMMDD_HHMMSS` | Custom directory name under `--results-dir` |
| `--results-dir` | `results` | Parent directory for run outputs |

---

## Stage 2: Judge the saved outputs

```bash
# Offline scripted judge
.venv/bin/python judge_and_report.py results/demo_run --offline

# Live judge (uses MAS_JUDGE_MODEL or claude-opus-4-8)
.venv/bin/python judge_and_report.py results/<run_id>
```

For each task present in both `baseline/` and `supervisor/`, `judge_run` makes
**four** structured-output calls:

1. **Pairwise ordering 1** (`judge_pairwise_1`): Response A = baseline,
   Response B = supervisor.
2. **Pairwise ordering 2** (`judge_pairwise_2`): Response A = supervisor,
   Response B = baseline.
3. **Rubric grading for baseline** (`judge_rubric_baseline`): 1–10 score +
   one-sentence justification for each of the task's 5 rubric criteria.
4. **Rubric grading for supervisor** (`judge_rubric_supervisor`): same rubric,
   graded independently.

A system wins pairwise only if it wins **both** orderings; otherwise the task
is recorded as `"tie"`. All judge token usage and cost are saved under
`judge_usage` in `judgments.json` and logged to `traces/judge.jsonl`, never
added to either system's totals.

---

## Stage 3: Render the comparison report

`judge_and_report.py` automatically calls `write_report(run_dir)` after judging,
writing `results/<run_id>/comparison_report.md` and printing the headline table
to stdout. You can re-render the report anytime without re-calling the judge:

```bash
.venv/bin/python judge_and_report.py results/<run_id> --report-only
```

The report contains four sections:

1. **Headline** — blind pairwise wins/ties, mean rubric score (1–10), total
   tokens, total cost (USD), total wall-clock seconds, LLM calls,
   critic-triggered revisions, and excluded judging overhead.
2. **Per-task quality** — pairwise winner, baseline vs. supervisor rubric
   means, and Δ per task.
3. **Per-task cost & latency** — tokens, USD cost, wall time, supervisor LLM
   calls, and revisions per task.
4. **Method** — summary of the experimental controls.
