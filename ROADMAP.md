# Roadmap — multi-agent-system

Project #5 in the **my_ten_agentic_ai** series: a supervisor-worker system in
LangGraph (planner → researcher/writer with isolated contexts → critic gate)
versus a single-agent baseline, compared on 10 tasks for LLM-judged quality,
tokens, cost, and wall-clock time.

One commit per phase; each phase leaves the repo in a working, tested state.
All phases are verifiable **offline** (scripted models); live runs need
`ANTHROPIC_API_KEY`.

- [x] **Phase 0 — Scaffold.** Git repo, `.venv`, dependencies (langgraph,
  langchain-anthropic, pytest), package skeleton, LangGraph smoke test.
- [x] **Phase 1 — Model & metrics layer.** Model factory (`ChatAnthropic`
  live / `ScriptedChatModel` offline), per-call usage capture (input/output/
  cache tokens), pricing table + cost computation, per-run JSONL trace.
- [x] **Phase 2 — Task suite.** 10 self-contained tasks (no web/tool access
  required): id, category, prompt, and a per-task judging rubric.
- [x] **Phase 3 — Single-agent baseline.** One-node LangGraph graph producing a
  `RunResult` (output, tokens, cost, wall time, trace) for any task.
- [ ] **Phase 4 — Supervisor-worker graph.** Planner decomposes the task into
  worker assignments; researcher and writer run with **isolated contexts**
  (each sees only its own brief, never the full conversation); critic gates
  the final output with an approve/revise loop (capped revisions).
- [ ] **Phase 5 — Experiment runner.** CLI that runs both systems over all 10
  tasks (offline or live), persisting outputs + metrics + transcripts under
  `results/<run_id>/`.
- [ ] **Phase 6 — LLM judge.** Blind pairwise A/B comparison (both orderings,
  position-bias controlled) plus per-rubric scoring; deterministic offline
  judge for tests.
- [ ] **Phase 7 — Comparison report.** `report.py` renders
  `comparison_report.md` (quality, tokens, cost, latency tables + per-task
  breakdown); full README; offline demo producing a sample report end-to-end.
