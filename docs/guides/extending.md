# Adding tasks and custom models

The codebase is modular so you can add new evaluation tasks, assign different
models to different supervisor roles, or plug in non-Anthropic LangChain chat
models without rewriting the runner or judge.

---

## Adding a new task

Tasks live in `TASKS` inside `multi_agent_system/tasks.py`. Append a `Task`
instance with a unique `id`, `category`, `title`, self-contained `prompt`, and
`rubric` list:

```python
Task(
    id="t11_incident_postmortem",
    category="postmortem",
    title="Database failover postmortem",
    prompt=(
        "Write a blameless postmortem for the following incident timeline. "
        "Include: executive summary, timeline, root cause, contributing "
        "factors, and 4 concrete action items with owners.\n\n---\n"
        "<embed full incident timeline here>"
    ),
    rubric=[
        "Accurately reflects every timestamp and fact in the timeline",
        "Maintains a blameless tone focused on systems rather than individuals",
        "Distinguishes root cause from contributing factors",
        "Action items are specific, verifiable, and assigned",
        "Readable by both engineering leadership and on-call engineers",
    ],
)
```

Keep tasks self-contained (no external URLs or tools) and avoid leaking the
rubric text into `prompt` so the internal critic and the external judge remain
separated.

---

## Using different models per supervisor role

`build_supervisor_graph` and `run_supervisor` accept a `models` dictionary
keyed by role: `planner`, `researcher`, `writer`, and `critic`. Implement the
`ModelProvider` protocol (`multi_agent_system/runner.py`) to mix model tiers:

```python
from langchain_core.language_models import BaseChatModel
from multi_agent_system.config import Config
from multi_agent_system.llm import make_chat_model
from multi_agent_system.tasks import Task

class TieredModelProvider:
    """Use Haiku for researchers, Opus for planning, writing, and critique."""

    def __init__(self, config: Config):
        self._strong = make_chat_model(config, model="claude-opus-4-8")
        self._fast = make_chat_model(config, model="claude-haiku-4-5")

    def models_for(self, task: Task, system: str) -> dict[str, BaseChatModel]:
        if system == "baseline":
            return {"baseline": self._strong}
        return {
            "planner": self._strong,
            "researcher": self._fast,
            "writer": self._strong,
            "critic": self._strong,
        }
```

Pass `TieredModelProvider(config)` directly to `run_comparison(...)`. Because
`UsageTracker` records the model ID on each individual `LLMCall`, dollar costs
are automatically billed at each role's own rate.

---

## Adding pricing for another model

If you swap in a different model ID (or another LangChain `BaseChatModel`
provider), add its `(input, output, cache_read, cache_write_5m)` rates per
million tokens to `PRICING` in `multi_agent_system/metrics.py`. Unknown model
IDs safely default to `$0.0000` without crashing.
