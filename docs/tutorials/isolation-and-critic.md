# 03 · Context isolation and critic revisions

`ScriptedChatModel` records the exact prompt text of every call in
`model.received`. That lets you verify two core guarantees of
`multi_agent_system/supervisor.py` directly in Python:

1. **Context isolation:** a researcher sees *only* its brief—never the raw task
   prompt or embedded source material—and the critic sees *only* the task and
   draft, never the research notes.
2. **Critic revision loop:** when the critic returns `verdict: "revise"`, the
   graph loops back to `write`, passing both the previous draft and the
   critic's feedback, up to `config.max_revisions`.

## Script a revision and inspect every role's prompt

```python
from multi_agent_system.config import Config
from multi_agent_system.llm import ScriptedChatModel
from multi_agent_system.supervisor import run_supervisor
from multi_agent_system.tasks import get_task

task_edit = get_task("t04_press_release_brief")
model = ScriptedChatModel(script=[
    {"subtasks": [
        {"worker": "researcher", "brief": "List key metrics to highlight in a VC brief."},
        {"worker": "writer", "brief": "Write a 60-second VC executive brief."},
    ]},
    "Metrics: YoY growth, deployments, total funding, undisclosed valuation.",
    "Draft v1: Northfield raised $48M.",
    {"verdict": "revise", "feedback": "Missing the 5 bullet facts and 2 investor questions."},
    "Draft v2: 3-sentence summary + 5 facts + 2 investor questions.",
    {"verdict": "approve", "feedback": "All required sections present."},
])
models = {r: model for r in ("planner", "researcher", "writer", "critic")}
res = run_supervisor(task_edit, models, Config(max_revisions=2))

print("Final output:  ", res.output)
print("Revisions:     ", res.n_revisions)
print("Critic verdict:", res.critic_verdict)
print("Call sequence: ", [c["label"] for c in res.usage["calls"]])
print("Researcher saw 'Northfield'?", "Northfield" in model.received[1])
print("Writer saw 'Northfield'?    ", "Northfield" in model.received[2])
print("Critic saw research notes?  ", "YoY growth" in model.received[3])
```

Actual output:

```text
Final output:   Draft v2: 3-sentence summary + 5 facts + 2 investor questions.
Revisions:      1
Critic verdict: approve
Call sequence:  ['planner', 'researcher_1', 'writer', 'critic', 'writer', 'critic']
Researcher saw 'Northfield'? False
Writer saw 'Northfield'?     True
Critic saw research notes?   False
```

## Reading the output

- `model.received[1]` (the researcher call) did **not** contain `"Northfield"`,
  even though `t04_press_release_brief` embeds the full Northfield Robotics
  press release. In live runs, the planner prompt explicitly instructs the
  planner to copy any required source material verbatim into a researcher's
  brief.
- `model.received[2]` (the writer call) **did** see `"Northfield"`, because the
  writer always receives the original task prompt alongside its writing brief
  and compiled research notes.
- `model.received[3]` (the critic call) did **not** see `"YoY growth"` from the
  research notes—the critic evaluates the deliverable purely against the task.
- Because the critic returned `"revise"` on Draft v1, the graph looped back to
  `write` (call 5) and `critic` (call 6), incrementing `res.n_revisions` to `1`.

If the critic keeps returning `"revise"` after `max_revisions` rewrites,
`route_after_critic` forces `finalize` and ships the last draft with
`critic_verdict = "revise"` (verified by
`tests/test_supervisor.py::test_revision_cap_forces_finalize`).
