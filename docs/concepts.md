# Concepts

This page explains the architectural design and experimental controls that keep
the supervisor-worker vs. single-agent comparison fair.

---

## 1. Isolating architecture from prompt effort

A common failure mode in multi-agent benchmarks is comparing a carefully
engineered multi-agent workflow against a minimal "answer this question"
single-agent prompt. Here:

- **Same model:** both systems read `Config.model` (default
  `claude-opus-4-8`). `LiveModelProvider` shares one stateless `ChatAnthropic`
  instance across the baseline and every supervisor role.
- **Equally serious baseline prompt:** `BASELINE_SYSTEM_PROMPT` instructs the
  single agent as a senior generalist expert to satisfy every explicit
  requirement (format, length, sections, constraints) for the stated audience
  with no preamble or meta-commentary.
- **Self-contained tasks:** none of the 10 tasks require web search, code
  execution, or external tools. When a task involves summarizing a press
  release (`t04`), analyzing a 6-week activation funnel (`t08`), or rewriting a
  memo (`t10`), the full source material is embedded directly in `task.prompt`.

---

## 2. Supervisor-worker topology and context isolation

The supervisor system (`multi_agent_system/supervisor.py`) is a LangGraph
`StateGraph` with explicit artifact passing instead of a shared chat history.

| Role | Structured output? | What it sees | What it never sees |
| --- | --- | --- | --- |
| **Planner** | Yes (`Plan`) | `PLANNER_PROMPT` + `task.prompt` | Worker outputs, judging rubric |
| **Researcher** (0–3) | No (plain text notes) | `RESEARCHER_PROMPT` + its own `brief` only | `task.prompt`, other briefs, other researchers' notes |
| **Writer** | No (plain text deliverable) | `WRITER_PROMPT` + `task.prompt` + writer `brief` + compiled `research_notes` (+ previous `draft` & `critic_feedback` on revisions) | Planner's internal conversation, raw researcher prompts |
| **Critic** | Yes (`CriticVerdict`) | `CRITIC_PROMPT` + `task.prompt` + current `draft` | `research_notes`, worker briefs, judging rubric |

### Plan normalization invariants

`_normalize_plan(plan)` enforces two structural invariants regardless of what
the planner model emits:

1. At most `MAX_RESEARCH_SUBTASKS = 3` researcher subtasks are kept.
2. Exactly one writer subtask is appended at the end. If the model omits a
   writer subtask, a default brief (`"Produce the deliverable exactly as the
   task requires."`) is injected.

For pure editing or self-contained tasks (such as `t10_memo_rewrite`), the
planner is instructed to emit **zero** researcher briefs; `research` becomes a
no-op and the writer prompt omits the `# Research notes` section cleanly.

### Capped revision loop

After `write` produces a draft, `critic` returns a `CriticVerdict` with
`verdict: Literal["approve", "revise"]` and `feedback: str`. The conditional
edge `route_after_critic` routes back to `write` **only** when:

```python
state["critic_verdict"] == "revise" and state["n_revisions"] < config.max_revisions
```

With the default `max_revisions = 2`, the writer can run at most 3 times
(initial draft + 2 revisions). If the critic still returns `"revise"` at the
cap, the graph routes to `finalize` and records `critic_verdict = "revise"`
alongside `n_revisions = 2` so unapproved cap-exits are visible in the results.

---

## 3. Blind, position-bias-controlled judging

LLM judges exhibit position bias (preferring whichever response appears first
or second). `multi_agent_system/judge.py` controls for this in three ways:

1. **Anonymization:** system names (`baseline`, `supervisor`) never appear in
   pairwise prompts—only `# Response A` and `# Response B`.
2. **Both orderings:** `judge_task` runs pairwise comparison twice:
   - Ordering 1: `A = baseline`, `B = supervisor`
   - Ordering 2: `A = supervisor`, `B = baseline`

   A system is awarded a win only when it wins **both** orderings. Any
   disagreement (for example, a judge that always picks Response A) resolves to
   `"tie"`.
3. **Independent rubric scoring:** each deliverable is graded separately on a
   1–10 scale against all 5 criteria of `task.rubric`, producing per-criterion
   scores, one-sentence justifications, and a mean score.

Crucially, the internal **critic** never sees `task.rubric`. It derives its
review checklist solely from `task.prompt`, preventing the supervisor from
overfitting to the judge's scoring sheet.

---

## 4. Token, cache, and cost accounting

Every call records `input_tokens`, `output_tokens`, `cache_read_tokens`,
`cache_creation_tokens`, and `duration_s` in `LLMCall`
(`multi_agent_system/metrics.py`). Dollar cost is computed as:

$$\text{cost}_{\text{USD}} = \frac{n_{\text{uncached}} \cdot r_{\text{in}} + n_{\text{cache\_read}} \cdot r_{\text{read}} + n_{\text{cache\_write}} \cdot r_{\text{write}} + n_{\text{out}} \cdot r_{\text{out}}}{10^6}$$

where $n_{\text{uncached}} = \max(0, n_{\text{in}} - n_{\text{cache\_read}} - n_{\text{cache\_write}})$.

Built-in pricing table (`PRICING` in `multi_agent_system/metrics.py`, USD per
million tokens):

| Model prefix | Input | Output | Cache read | Cache write (5m) |
| --- | ---: | ---: | ---: | ---: |
| `claude-fable-5` | \$10.00 | \$50.00 | \$1.00 | \$12.50 |
| `claude-opus-4-8` / `4-7` / `4-6` | \$5.00 | \$25.00 | \$0.50 | \$6.25 |
| `claude-sonnet-5` / `4-6` | \$3.00 | \$15.00 | \$0.30 | \$3.75 |
| `claude-haiku-4-5` | \$1.00 | \$5.00 | \$0.10 | \$1.25 |

`pricing_for(model)` matches exact IDs and date-suffixed prefixes (returning
`None` and `$0.0000` for unknown or `"scripted"` models). In offline mode,
`ScriptedChatModel` synthesizes token counts at roughly `max(1, len(text) // 4)`
so the entire metrics and reporting pipeline runs identically without an API
key.
