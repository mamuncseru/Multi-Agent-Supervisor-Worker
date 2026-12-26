# Roadmap

The project was built in eight phases (0–7), one commit per phase, with every
phase leaving the repository in a working, offline-tested state. The original
checklist is in
[`ROADMAP.md`](https://github.com/mamuncseru/Multi-Agent-Supervisor-Worker/blob/main/ROADMAP.md).

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Scaffold — git repo, `.venv`, LangGraph + `langchain-anthropic` deps, package skeleton, smoke tests | ✅ Done |
| 1 | Model & metrics layer — `ChatAnthropic` factory, `ScriptedChatModel` with synthetic usage, pricing + cost math, JSONL traces | ✅ Done |
| 2 | Task suite — 10 self-contained tasks across 10 categories with embedded source material and 5-criterion rubrics | ✅ Done |
| 3 | Single-agent baseline — one-node LangGraph graph producing shared `RunResult` | ✅ Done |
| 4 | Supervisor-worker graph — planner structured decomposition, isolated researcher/writer contexts, capped critic approve/revise loop | ✅ Done |
| 5 | Experiment runner — `LiveModelProvider` / `OfflineModelProvider`, per-run persistence, `run_comparison.py` CLI | ✅ Done |
| 6 | LLM judge — blind pairwise in both orderings (position-bias controlled), per-criterion rubric scoring, separate judge usage tracking | ✅ Done |
| 7 | Comparison report — `report.py` markdown renderer, `judge_and_report.py` CLI, offline demo pipeline, full README | ✅ Done |

## Natural next extensions

All planned phases are complete. If you build on this harness, three extensions
fit directly into the existing abstractions:

- **Parallel researcher execution:** `supervisor.py` currently runs researcher
  subtasks sequentially inside the `research` node. Converting `research` to
  LangGraph `Send` fan-out reduces wall-clock latency when the planner emits
  2–3 researcher briefs, without changing token cost or context isolation.
- **Role-specific models:** `build_supervisor_graph` already accepts a
  `models: dict[str, BaseChatModel]` mapping (`planner`, `researcher`,
  `writer`, `critic`). Pairing a smaller model (such as `claude-haiku-4-5`)
  for researchers with a flagship model for the writer/critic is a one-class
  change in `ModelProvider`.
- **Live multi-model sweep:** running `run_comparison.py --model ...` across
  Haiku, Sonnet, and Opus tiers tests whether multi-agent orchestration helps
  smaller models more than larger ones.
