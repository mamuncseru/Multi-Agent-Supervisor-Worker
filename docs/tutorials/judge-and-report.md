# 04 · Blind judging and report generation

This tutorial demonstrates how `multi_agent_system/judge.py` cancels position
bias in pairwise judging, how `LLMCall` computes dollar cost with prompt
caching, and how to run the full 10-task offline demo.

## 1. Position-bias control in action

`judge_task` queries the judge twice for pairwise comparison:

1. `A = baseline`, `B = supervisor`
2. `A = supervisor`, `B = baseline`

A system scores a win only if it wins **both** orderings. Watch what happens
when a consistent judge vs. a position-biased judge (one that always picks
Response A) evaluates the same two outputs:

```python
from multi_agent_system.judge import judge_task
from multi_agent_system.llm import ScriptedChatModel
from multi_agent_system.metrics import UsageTracker
from multi_agent_system.tasks import get_task

task_tls = get_task("t01_tls_explainer")
outputs = {"baseline": "Short answer.", "supervisor": "Detailed answer."}

# Case A: Judge prefers supervisor in both orderings (B then A)
m_consistent = ScriptedChatModel(script=[
    {"winner": "B", "reasoning": "B covers TLS 1.3 1-RTT and failure modes."},
    {"winner": "A", "reasoning": "A covers TLS 1.3 1-RTT and failure modes."},
    {"scores": [{"criterion": c, "score": 6, "justification": "brief"} for c in task_tls.rubric]},
    {"scores": [{"criterion": c, "score": 9, "justification": "thorough"} for c in task_tls.rubric]},
])
j_consistent = judge_task(task_tls, outputs, m_consistent, UsageTracker())
print("Consistent winner:", j_consistent.pairwise_winner,
      "| rubric means:", j_consistent.rubric_scores["baseline"]["mean"],
      "vs", j_consistent.rubric_scores["supervisor"]["mean"])

# Case B: Position-biased judge always picks Response A -> forced tie
m_biased = ScriptedChatModel(script=[
    {"winner": "A", "reasoning": "First response reads well."},
    {"winner": "A", "reasoning": "First response reads well."},
    {"scores": [{"criterion": c, "score": 7, "justification": "ok"} for c in task_tls.rubric]},
    {"scores": [{"criterion": c, "score": 7, "justification": "ok"} for c in task_tls.rubric]},
])
tracker_b = UsageTracker()
j_biased = judge_task(task_tls, outputs, m_biased, tracker_b)
print("Position-biased winner:", j_biased.pairwise_winner,
      "| judge calls:", tracker_b.summary()["n_llm_calls"])
```

Actual output:

```text
Consistent winner: supervisor | rubric means: 6.0 vs 9.0
Position-biased winner: tie | judge calls: 4
```

## 2. Checking dollar cost math with cache tokens

In live runs, `LLMCall.cost_usd` (`multi_agent_system/metrics.py`) separates
uncached input tokens from cache reads (0.1x input rate) and 5-minute cache
writes (1.25x input rate):

```python
from multi_agent_system.metrics import LLMCall

call = LLMCall(
    label="writer",
    model="claude-opus-4-8",
    input_tokens=4_000,
    output_tokens=1_200,
    cache_read_tokens=2_000,
    cache_creation_tokens=0,
)
print(f"Cost for claude-opus-4-8 call: ${call.cost_usd:.6f}")
```

Actual output:

```text
Cost for claude-opus-4-8 call: $0.041000
```

Verification: `2,000` uncached input tokens at `$5/M` (`$0.010`) + `2,000`
cache-read tokens at `$0.50/M` (`$0.001`) + `1,200` output tokens at `$25/M`
(`$0.030`) = `$0.041000`.

## 3. Run the full 10-task pipeline and render the report

```bash
.venv/bin/python examples/offline_demo.py
```

This writes `results/offline_demo/comparison_report.md` along with every
intermediate JSON artifact and JSONL trace. See [Results](../results.md) for
the full rendered tables and [Reading JSONL traces](../guides/traces.md) to
inspect the raw event logs.
