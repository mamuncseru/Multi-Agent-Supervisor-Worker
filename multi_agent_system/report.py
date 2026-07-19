"""Render a persisted comparison run + judgments into a markdown report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .tasks import get_task

SYSTEMS = ("baseline", "supervisor")


def aggregate(index: dict[str, Any], judgments: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the headline numbers from results.json + judgments."""
    wins = {"baseline": 0, "supervisor": 0, "tie": 0}
    rubric_totals = {s: 0.0 for s in SYSTEMS}
    for j in judgments:
        wins[j["pairwise_winner"]] += 1
        for system in SYSTEMS:
            rubric_totals[system] += j["rubric_scores"][system]["mean"]

    n_judged = len(judgments)
    totals: dict[str, dict[str, float]] = {}
    for system in SYSTEMS:
        per_task = index.get(system, {})
        totals[system] = {
            "tasks": len(per_task),
            "input_tokens": sum(m["input_tokens"] for m in per_task.values()),
            "output_tokens": sum(m["output_tokens"] for m in per_task.values()),
            "total_tokens": sum(m["total_tokens"] for m in per_task.values()),
            "cost_usd": sum(m["cost_usd"] for m in per_task.values()),
            "wall_time_s": sum(m["wall_time_s"] for m in per_task.values()),
            "llm_calls": sum(m["n_llm_calls"] for m in per_task.values()),
            "mean_rubric": (round(rubric_totals[system] / n_judged, 2)
                            if n_judged else 0.0),
        }
    totals["supervisor"]["revisions"] = sum(
        m["n_revisions"] for m in index.get("supervisor", {}).values())
    return {"wins": wins, "n_judged": n_judged, "totals": totals}


def _ratio(supervisor: float, baseline: float) -> str:
    if baseline == 0:
        return "—"
    return f"{supervisor / baseline:.2f}x"


def build_report(run_dir: Path) -> str:
    config = json.loads((run_dir / "config.json").read_text())
    index = json.loads((run_dir / "results.json").read_text())
    judgments_data = json.loads((run_dir / "judgments.json").read_text())
    judgments = judgments_data["judgments"]
    judge_usage = judgments_data["judge_usage"]
    agg = aggregate(index, judgments)
    wins, totals = agg["wins"], agg["totals"]
    b, s = totals["baseline"], totals["supervisor"]
    offline = "Offline" in config.get("provider", "")

    lines: list[str] = []
    add = lines.append
    add("# Supervisor-worker vs single-agent — comparison report")
    add("")
    add(f"- **Run:** `{config['run_id']}`"
        + (" *(offline demo — canned model responses; numbers illustrate the "
           "pipeline, not real model behavior)*" if offline else ""))
    add(f"- **Model (both systems):** `{config['model']}` — "
        f"**Judge model:** `{config['judge_model']}`")
    add(f"- **Tasks:** {len(config['task_ids'])} — "
        f"**Judged:** {agg['n_judged']} — "
        f"**Max critic revisions:** {config['max_revisions']}")
    add("")
    add("## Headline")
    add("")
    add("| Metric | Baseline | Supervisor | Supervisor / Baseline |")
    add("|---|---:|---:|---:|")
    add(f"| Blind pairwise wins | {wins['baseline']} | {wins['supervisor']} | "
        f"{wins['tie']} ties |")
    add(f"| Mean rubric score (1-10) | {b['mean_rubric']:.2f} | "
        f"{s['mean_rubric']:.2f} | "
        f"{_ratio(s['mean_rubric'], b['mean_rubric'])} |")
    add(f"| Total tokens | {b['total_tokens']:,} | {s['total_tokens']:,} | "
        f"{_ratio(s['total_tokens'], b['total_tokens'])} |")
    add(f"| Total cost (USD) | ${b['cost_usd']:.4f} | ${s['cost_usd']:.4f} | "
        f"{_ratio(s['cost_usd'], b['cost_usd'])} |")
    add(f"| Total wall-clock (s) | {b['wall_time_s']:.1f} | "
        f"{s['wall_time_s']:.1f} | "
        f"{_ratio(s['wall_time_s'], b['wall_time_s'])} |")
    add(f"| LLM calls | {b['llm_calls']} | {s['llm_calls']} | "
        f"{_ratio(s['llm_calls'], b['llm_calls'])} |")
    add(f"| Critic-triggered revisions | — | {s['revisions']} | |")
    add("")
    add(f"Judging overhead (not counted above): "
        f"{judge_usage['total_tokens']:,} tokens, "
        f"${judge_usage['cost_usd']:.4f} across "
        f"{judge_usage['n_llm_calls']} judge calls.")
    add("")

    add("## Per-task quality")
    add("")
    add("| Task | Category | Pairwise winner | Rubric: baseline | "
        "Rubric: supervisor | Δ |")
    add("|---|---|---|---:|---:|---:|")
    for j in judgments:
        task = get_task(j["task_id"])
        rb = j["rubric_scores"]["baseline"]["mean"]
        rs = j["rubric_scores"]["supervisor"]["mean"]
        add(f"| {task.id} | {task.category} | **{j['pairwise_winner']}** | "
            f"{rb:.1f} | {rs:.1f} | {rs - rb:+.1f} |")
    add("")

    add("## Per-task cost & latency")
    add("")
    add("| Task | Tokens: b | Tokens: s | Cost: b | Cost: s | Time: b | "
        "Time: s | Calls: s | Revisions |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for task_id in index["baseline"]:
        mb = index["baseline"][task_id]
        ms = index["supervisor"].get(task_id)
        if ms is None:
            continue
        add(f"| {task_id} | {mb['total_tokens']:,} | {ms['total_tokens']:,} | "
            f"${mb['cost_usd']:.4f} | ${ms['cost_usd']:.4f} | "
            f"{mb['wall_time_s']:.1f}s | {ms['wall_time_s']:.1f}s | "
            f"{ms['n_llm_calls']} | {ms['n_revisions']} |")
    add("")

    add("## Method")
    add("")
    add("- Both systems use the same model and equally serious prompts; the "
        "comparison isolates *architecture* (planner → specialist workers "
        "with isolated contexts → critic gate) against a single call.")
    add("- **Quality** is measured two ways: (1) blind pairwise — the judge "
        "sees anonymized responses A/B and is queried in *both* orderings; "
        "a system scores a win only when it wins both, otherwise the task "
        "is a tie (position-bias control); (2) per-criterion rubric scores "
        "(1-10) against each task's rubric, graded per output.")
    add("- The internal critic never sees the judging rubric; it derives "
        "requirements from the task prompt alone.")
    add("- Tokens/cost cover every LLM call a system made (planner, workers, "
        "critic included). Judge usage is reported separately and excluded.")
    add("- Wall-clock time is end-to-end per system per task; supervisor "
        "workers run sequentially in this implementation.")
    add("")
    return "\n".join(lines)


def write_report(run_dir: Path) -> Path:
    path = run_dir / "comparison_report.md"
    path.write_text(build_report(run_dir))
    return path
