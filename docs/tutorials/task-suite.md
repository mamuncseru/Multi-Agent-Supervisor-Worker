# 01 · Inspect the 10-task suite

Every task in `multi_agent_system/tasks.py` is a frozen `Task` dataclass with
five fields: `id`, `category`, `title`, `prompt`, and `rubric`. Tasks are
deliberately self-contained—no web search or external tools—so the baseline
and supervisor compete purely on reasoning and orchestration.

## List all 10 tasks and inspect one rubric

Run this from the repository root:

```python
from multi_agent_system.tasks import TASKS, get_task

print(f"Total tasks: {len(TASKS)}")
for t in TASKS:
    print(f"  {t.id:<26} {t.category:<22} {len(t.rubric)} criteria | {t.title}")

t = get_task("t04_press_release_brief")
print(f"\nTask: {t.id} ({t.title})")
print(f"Prompt length: {len(t.prompt)} chars")
for i, c in enumerate(t.rubric, 1):
    print(f"  {i}. {c}")
```

Actual output:

```text
Total tasks: 10
  t01_tls_explainer          technical_explainer    5 criteria | Explain the TLS handshake
  t02_db_comparison          comparative_analysis   5 criteria | PostgreSQL vs MongoDB recommendation
  t03_url_shortener_design   design_doc             5 criteria | URL shortener design doc
  t04_press_release_brief    summarization          5 criteria | Executive brief from a press release
  t05_ml_study_plan          planning               5 criteria | 12-week ML study plan
  t06_monorepo_memo          persuasive_memo        5 criteria | Monorepo adoption memo
  t07_git_tutorial           tutorial               5 criteria | Git branching tutorial
  t08_metrics_analysis       data_analysis          5 criteria | Activation funnel analysis
  t09_api_docs               documentation          5 criteria | Webhooks API documentation
  t10_memo_rewrite           editing                5 criteria | Rewrite a bureaucratic memo

Task: t04_press_release_brief (Executive brief from a press release)
Prompt length: 1356 chars
  1. Faithful to the source — no invented or distorted facts
  2. Picks the genuinely decision-relevant facts (growth, deployments, total raised, undisclosed valuation)
  3. Follows the requested three-part format exactly
  4. Investor questions are sharp and non-obvious
  5. Concise enough to actually read in ~60 seconds
```

## Why the suite spans 10 categories

Some tasks are natural fits for decomposition and research (such as
`t03_url_shortener_design`, `t02_db_comparison`, and `t09_api_docs`), while
others are pure summarization or editing where extra planning layers may add
tokens without improving quality (`t04_press_release_brief`,
`t10_memo_rewrite`).

Three tasks embed their complete source material directly in `task.prompt`:

- `t04_press_release_brief` — a 14-sentence Northfield Robotics Series B press
  release (`_PRESS_RELEASE_SOURCE`).
- `t08_metrics_analysis` — a 6-week SaaS activation funnel table for "Ledgerly"
  (`_METRICS_SOURCE`).
- `t10_memo_rewrite` — a bureaucratic dashboard-migration announcement
  (`_REWRITE_SOURCE`).

In the next tutorial, you will run both LangGraph systems on `t01_tls_explainer`.
