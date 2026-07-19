"""Phase 7 tests: aggregation and report rendering, fully offline."""

import json
from pathlib import Path

from multi_agent_system.config import Config
from multi_agent_system.judge import judge_run, offline_judge_model
from multi_agent_system.report import aggregate, build_report, write_report
from multi_agent_system.runner import OfflineModelProvider, run_comparison
from multi_agent_system.tasks import get_task

import judge_and_report as jr_cli


def _quiet(*args, **kwargs):
    pass


def _full_offline_run(tmp_path: Path, task_ids: list[str]) -> Path:
    tasks = [get_task(t) for t in task_ids]
    run = run_comparison(tasks, Config(), OfflineModelProvider(),
                         results_dir=tmp_path, run_id="report_run", log=_quiet)
    judge_run(run.run_dir, tasks, offline_judge_model(tasks), log=_quiet)
    return run.run_dir


def test_report_renders(tmp_path: Path):
    run_dir = _full_offline_run(
        tmp_path, ["t01_tls_explainer", "t02_db_comparison"])
    path = write_report(run_dir)

    assert path.name == "comparison_report.md"
    text = path.read_text()
    assert "## Headline" in text
    assert "| Blind pairwise wins | 0 | 2 | 0 ties |" in text
    assert "t01_tls_explainer" in text and "t02_db_comparison" in text
    assert "offline demo" in text  # provenance flagged for offline runs
    assert "## Method" in text


def test_report_totals_match_index(tmp_path: Path):
    run_dir = _full_offline_run(tmp_path, ["t03_url_shortener_design"])
    index = json.loads((run_dir / "results.json").read_text())
    text = build_report(run_dir)
    expected = index["supervisor"]["t03_url_shortener_design"]["total_tokens"]
    assert f"{expected:,}" in text


def test_aggregate_handles_ties():
    index = {
        "baseline": {"t": {"input_tokens": 10, "output_tokens": 5,
                           "total_tokens": 15, "cost_usd": 0.1,
                           "wall_time_s": 1.0, "n_llm_calls": 1,
                           "n_revisions": 0, "critic_verdict": ""}},
        "supervisor": {"t": {"input_tokens": 30, "output_tokens": 15,
                             "total_tokens": 45, "cost_usd": 0.3,
                             "wall_time_s": 3.0, "n_llm_calls": 4,
                             "n_revisions": 1, "critic_verdict": "approve"}},
    }
    judgments = [{
        "task_id": "t", "pairwise_winner": "tie",
        "rubric_scores": {"baseline": {"mean": 7.0},
                          "supervisor": {"mean": 7.0}},
    }]
    agg = aggregate(index, judgments)
    assert agg["wins"] == {"baseline": 0, "supervisor": 0, "tie": 1}
    assert agg["totals"]["supervisor"]["revisions"] == 1
    assert agg["totals"]["baseline"]["mean_rubric"] == 7.0


def test_judge_and_report_cli(tmp_path: Path, capsys):
    tasks = ["t04_press_release_brief", "t05_ml_study_plan"]
    run = run_comparison([get_task(t) for t in tasks], Config(),
                         OfflineModelProvider(), results_dir=tmp_path,
                         run_id="cli_run", log=_quiet)

    rc = jr_cli.main([str(run.run_dir), "--offline"])
    assert rc == 0
    assert (run.run_dir / "comparison_report.md").is_file()
    assert "Blind pairwise wins" in capsys.readouterr().out

    # --report-only re-renders without a judge model
    assert jr_cli.main([str(run.run_dir), "--report-only"]) == 0


def test_judge_and_report_cli_bad_dir(tmp_path: Path, capsys):
    assert jr_cli.main([str(tmp_path / "nope")]) == 1
