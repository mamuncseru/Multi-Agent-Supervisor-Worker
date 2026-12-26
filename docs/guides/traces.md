# Reading JSONL traces and artifacts

Every run writes a self-contained directory under `results/<run_id>/`. This
makes it easy to audit why the supervisor revised a draft, inspect what a
researcher actually produced, or verify judge reasoning without re-running
models.

---

## Directory layout

```text
results/<run_id>/
  config.json                    # run_id, model, judge_model, max_revisions, provider, task_ids
  results.json                   # summary metric index for baseline & supervisor
  baseline/<task_id>.json        # full RunResult dict (output, usage, wall_time_s)
  supervisor/<task_id>.json      # full RunResult dict (+ plan, n_revisions, critic_verdict)
  outputs/<system>__<task_id>.md # raw deliverable text for human reading
  traces/<system>__<task_id>.jsonl
  traces/judge.jsonl             # all judge calls and final TaskJudgment events
  judgments.json                 # pairwise details, per-criterion rubric scores, judge_usage
  comparison_report.md           # rendered markdown report
```

## Example supervisor trace

Each line in `traces/supervisor__<task_id>.jsonl` is a timestamped JSON event.
Here is a real trace from `results/offline_demo/traces/supervisor__t01_tls_explainer.jsonl`:

```json
{"ts": 1784444441.727, "type": "node", "name": "planner"}
{"ts": 1784444441.728, "type": "llm_call", "label": "planner", "model": "scripted", "input_tokens": 276, "output_tokens": 50, "cache_read_tokens": 0, "cache_creation_tokens": 0, "duration_s": 0.0, "cost_usd": 0.0}
{"ts": 1784444441.728, "type": "plan", "subtasks": [{"worker": "researcher", "brief": "Gather the key facts needed for: Explain the TLS handshake."}, {"worker": "writer", "brief": "Produce the deliverable for: Explain the TLS handshake."}]}
{"ts": 1784444441.728, "type": "node", "name": "researcher_1"}
{"ts": 1784444441.728, "type": "llm_call", "label": "researcher_1", "model": "scripted", "input_tokens": 93, "output_tokens": 11, "cache_read_tokens": 0, "cache_creation_tokens": 0, "duration_s": 0.0, "cost_usd": 0.0}
{"ts": 1784444441.728, "type": "node", "name": "writer", "revision": false}
{"ts": 1784444441.729, "type": "llm_call", "label": "writer", "model": "scripted", "input_tokens": 227, "output_tokens": 32, "cache_read_tokens": 0, "cache_creation_tokens": 0, "duration_s": 0.0, "cost_usd": 0.0}
{"ts": 1784444441.729, "type": "node", "name": "critic"}
{"ts": 1784444441.729, "type": "llm_call", "label": "critic", "model": "scripted", "input_tokens": 241, "output_tokens": 15, "cache_read_tokens": 0, "cache_creation_tokens": 0, "duration_s": 0.0, "cost_usd": 0.0}
{"ts": 1784444441.729, "type": "critic_verdict", "verdict": "approve", "feedback": "meets the requirements"}
{"ts": 1784444441.73, "type": "final_output", "system": "supervisor", "task_id": "t01_tls_explainer", "chars": 129, "n_revisions": 0, "critic_verdict": "approve"}
```

## Event types

| `type` | Emitted by | Fields |
| --- | --- | --- |
| `node` | `baseline.py`, `supervisor.py` | `name` (`baseline_agent`, `planner`, `researcher_i`, `writer`, `critic`), `revision` (writer only) |
| `llm_call` | `tracked_invoke`, `tracked_structured` | `label`, `model`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_creation_tokens`, `duration_s`, `cost_usd` |
| `plan` | `supervisor.py` | `subtasks` (normalized list of `{worker, brief}`) |
| `critic_verdict` | `supervisor.py` | `verdict` (`approve` / `revise`), `feedback` |
| `final_output` | `baseline.py`, `supervisor.py` | `system`, `task_id`, `chars` (+ `n_revisions`, `critic_verdict` for supervisor) |
| `judgment` | `judge.py` (`traces/judge.jsonl`) | `task_id`, `pairwise_winner`, `pairwise_details`, `rubric_scores` |

Use `multi_agent_system.tracing.read_trace(Path(...))` to load any trace file
as a list of dicts for post-hoc analysis.
