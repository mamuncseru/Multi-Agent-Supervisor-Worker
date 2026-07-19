"""Phase 5 tests: comparison runner persistence and CLI, fully offline."""

import json
from pathlib import Path

from multi_agent_system.config import Config
from multi_agent_system.runner import (
    OfflineModelProvider,
    load_results,
    run_comparison,
)
from multi_agent_system.tasks import get_task

import run_comparison as cli


def _quiet(*args, **kwargs):
    pass


def test_run_comparison_layout(tmp_path: Path):
    tasks = [get_task("t01_tls_explainer"), get_task("t04_press_release_brief")]
    run = run_comparison(tasks, Config(), OfflineModelProvider(),
                         results_dir=tmp_path, run_id="testrun", log=_quiet)

    assert run.run_dir == tmp_path / "testrun"
    for system in ("baseline", "supervisor"):
        for task in tasks:
            assert (run.run_dir / system / f"{task.id}.json").is_file()
            assert (run.run_dir / "outputs" / f"{system}__{task.id}.md").is_file()
            assert (run.run_dir / "traces" / f"{system}__{task.id}.jsonl").is_file()

    index = json.loads((run.run_dir / "results.json").read_text())
    assert set(index) == {"baseline", "supervisor"}
    entry = index["supervisor"]["t01_tls_explainer"]
    assert entry["n_llm_calls"] == 4  # planner, researcher, writer, critic
    assert entry["critic_verdict"] == "approve"
    assert index["baseline"]["t01_tls_explainer"]["n_llm_calls"] == 1


def test_load_results_roundtrip(tmp_path: Path):
    tasks = [get_task("t02_db_comparison")]
    run = run_comparison(tasks, Config(), OfflineModelProvider(),
                         results_dir=tmp_path, run_id="rt", log=_quiet)
    loaded = load_results(run.run_dir)

    original = run.results["supervisor"]["t02_db_comparison"]
    restored = loaded["supervisor"]["t02_db_comparison"]
    assert restored.output == original.output
    assert restored.usage["total_tokens"] == original.usage["total_tokens"]
    assert restored.plan == original.plan


def test_offline_outputs_differ_by_system(tmp_path: Path):
    tasks = [get_task("t03_url_shortener_design")]
    run = run_comparison(tasks, Config(), OfflineModelProvider(),
                         results_dir=tmp_path, run_id="d", log=_quiet)
    baseline_out = run.results["baseline"]["t03_url_shortener_design"].output
    supervisor_out = run.results["supervisor"]["t03_url_shortener_design"].output
    assert baseline_out != supervisor_out


def test_cli_offline(tmp_path: Path, capsys):
    rc = cli.main(["--offline", "--tasks", "t05_ml_study_plan",
                   "--results-dir", str(tmp_path), "--run-id", "clirun"])
    assert rc == 0
    assert (tmp_path / "clirun" / "results.json").is_file()
    assert "Done." in capsys.readouterr().out


def test_cli_live_without_key_fails(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    rc = cli.main(["--tasks", "t05_ml_study_plan",
                   "--results-dir", str(tmp_path)])
    assert rc == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
