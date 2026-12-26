# Running a live Claude comparison

All code and tests run offline by default. When you are ready to measure real
Claude quality, token usage, dollar cost, and latency, export
`ANTHROPIC_API_KEY` and run the two CLIs.

---

## 1. Environment variables

`Config.from_env()` (`multi_agent_system/config.py`) reads:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | *(required for live)* | Authenticates `ChatAnthropic` |
| `MAS_MODEL` | `claude-opus-4-8` | Model used by **both** baseline and supervisor |
| `MAS_JUDGE_MODEL` | `claude-opus-4-8` | Model used by `judge_and_report.py` |

## 2. Spot-check on two tasks first

Before running all 10 tasks, test your key and inspect real outputs on a
two-task subset (one research-heavy task and one editing task):

```bash
export ANTHROPIC_API_KEY=sk-ant-...

.venv/bin/python run_comparison.py \
  --tasks t01_tls_explainer,t10_memo_rewrite \
  --run-id live_smoke

.venv/bin/python judge_and_report.py results/live_smoke
```

Inspect `results/live_smoke/comparison_report.md` and the deliverables under
`results/live_smoke/outputs/`.

## 3. Run the full 10-task benchmark

```bash
.venv/bin/python run_comparison.py --run-id opus_full
.venv/bin/python judge_and_report.py results/opus_full
```

To compare a different model tier (for example, Sonnet or Haiku) while keeping
the judge on Opus:

```bash
export MAS_JUDGE_MODEL=claude-opus-4-8
.venv/bin/python run_comparison.py --model claude-sonnet-4-6 --run-id sonnet_full
.venv/bin/python judge_and_report.py results/sonnet_full
```

## 4. Expected LLM call count per live run

For a full 10-task run (`max_revisions = 2`):

- **Baseline:** exactly **10 calls** (1 per task).
- **Supervisor:** **30 to 100 calls** depending on how many researcher briefs
  the planner emits (0–3) and how many critic revisions fire (0–2):
  - Minimum (0 researchers, 0 revisions): 3 calls/task (`planner`, `writer`, `critic`).
  - Typical (1–2 researchers, 0–1 revision): 4–7 calls/task.
  - Maximum (3 researchers, 2 revisions): 10 calls/task (`planner` + 3 `researcher` + 3 `writer` + 3 `critic`).
- **Judge:** exactly **40 calls** (4 per task: 2 swapped pairwise + 2 rubric
  gradings), tracked separately under `judge_usage`.

## 5. Re-rendering without re-spending

`judgments.json` and `results.json` persist everything needed to build the
report. If you tweak formatting in `multi_agent_system/report.py`, re-render
for free:

```bash
.venv/bin/python judge_and_report.py results/opus_full --report-only
```
