# 02 · Run both LangGraph systems offline

Both `baseline.py` and `supervisor.py` return the same `RunResult` dataclass
(`multi_agent_system/results.py`), which captures the final deliverable text,
aggregated token and cost usage (`UsageTracker.summary()`), wall-clock time,
and—for the supervisor—the emitted plan, revision count, and final critic
verdict.

## Invoke both systems on one task

`OfflineModelProvider` constructs `ScriptedChatModel` instances with canned
responses and synthetic token usage (`max(1, len(text) // 4)`):

```python
from multi_agent_system.baseline import run_baseline
from multi_agent_system.config import Config
from multi_agent_system.runner import OfflineModelProvider
from multi_agent_system.supervisor import run_supervisor
from multi_agent_system.tasks import get_task

task = get_task("t01_tls_explainer")
provider = OfflineModelProvider()
cfg = Config()

b_res = run_baseline(task, provider.models_for(task, "baseline")["baseline"])
s_res = run_supervisor(task, provider.models_for(task, "supervisor"), cfg)

print("Baseline:  ", b_res.usage["n_llm_calls"], "calls,", b_res.usage["total_tokens"], "tokens")
print("Supervisor:", s_res.usage["n_llm_calls"], "calls,", s_res.usage["total_tokens"], "tokens,",
      "revisions:", s_res.n_revisions, "verdict:", s_res.critic_verdict)
print("Supervisor call sequence:", [c["label"] for c in s_res.usage["calls"]])
```

Actual output:

```text
Baseline:   1 calls, 205 tokens
Supervisor: 4 calls, 945 tokens, revisions: 0 verdict: approve
Supervisor call sequence: ['planner', 'researcher_1', 'writer', 'critic']
```

## What just happened

- **Baseline** ran a single LangGraph node (`agent`) with
  `BASELINE_SYSTEM_PROMPT` and `task.prompt`: 1 LLM call, 205 synthetic tokens.
- **Supervisor** ran five LangGraph nodes (`planner → research → write →
  critic → finalize`). `OfflineModelProvider` scripted one researcher subtask
  and an immediate critic `"approve"`, resulting in 4 LLM calls and 945
  synthetic tokens (4.61x the baseline on this task).

Next, Tutorial 03 scripts a custom scenario to verify worker context isolation
and trigger the critic revision loop.
