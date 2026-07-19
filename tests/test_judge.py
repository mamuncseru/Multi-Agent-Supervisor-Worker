"""Phase 6 tests: blind pairwise with position-bias control, rubric scoring."""

from pathlib import Path

from multi_agent_system.config import Config
from multi_agent_system.judge import (
    judge_run,
    judge_task,
    load_judgments,
    offline_judge_model,
)
from multi_agent_system.llm import ScriptedChatModel
from multi_agent_system.metrics import UsageTracker
from multi_agent_system.runner import OfflineModelProvider, run_comparison
from multi_agent_system.tasks import get_task

OUTPUTS = {"baseline": "first candidate answer text",
           "supervisor": "second candidate answer text"}


def rubric_item(task, score):
    return {"scores": [
        {"criterion": c, "score": score, "justification": "j"}
        for c in task.rubric
    ]}


def _judge_with(task, pairwise_1, pairwise_2, score_b=7, score_s=8):
    model = ScriptedChatModel(script=[
        pairwise_1, pairwise_2,
        rubric_item(task, score_b), rubric_item(task, score_s),
    ])
    return model, judge_task(task, OUTPUTS, model, UsageTracker())


def test_consistent_winner_across_orderings():
    task = get_task("t01_tls_explainer")
    # Ordering 1: A=baseline,B=supervisor. Ordering 2: swapped.
    _, judgment = _judge_with(
        task,
        {"winner": "B", "reasoning": "better"},   # supervisor
        {"winner": "A", "reasoning": "better"},   # supervisor again
    )
    assert judgment.pairwise_winner == "supervisor"


def test_position_bias_yields_tie():
    task = get_task("t01_tls_explainer")
    # A judge that always picks position A maps to different systems -> tie.
    _, judgment = _judge_with(
        task,
        {"winner": "A", "reasoning": "first looks nice"},  # baseline
        {"winner": "A", "reasoning": "first looks nice"},  # supervisor
    )
    assert judgment.pairwise_winner == "tie"


def test_explicit_tie():
    task = get_task("t02_db_comparison")
    _, judgment = _judge_with(
        task,
        {"winner": "tie", "reasoning": "equal"},
        {"winner": "tie", "reasoning": "equal"},
    )
    assert judgment.pairwise_winner == "tie"


def test_rubric_means():
    task = get_task("t03_url_shortener_design")
    _, judgment = _judge_with(
        task,
        {"winner": "B", "reasoning": "r"},
        {"winner": "A", "reasoning": "r"},
        score_b=6, score_s=9,
    )
    assert judgment.rubric_scores["baseline"]["mean"] == 6.0
    assert judgment.rubric_scores["supervisor"]["mean"] == 9.0
    assert len(judgment.rubric_scores["baseline"]["per_criterion"]) == len(task.rubric)


def test_judge_is_blind():
    task = get_task("t04_press_release_brief")
    model, _ = _judge_with(
        task,
        {"winner": "B", "reasoning": "r"},
        {"winner": "A", "reasoning": "r"},
    )
    # The two pairwise prompts must never leak system names.
    for received in model.received[:2]:
        assert "baseline" not in received.lower()
        assert "supervisor" not in received.lower()
        assert "Response A" in received and "Response B" in received


def test_judge_run_end_to_end(tmp_path: Path):
    tasks = [get_task("t01_tls_explainer"), get_task("t02_db_comparison")]
    run = run_comparison(tasks, Config(), OfflineModelProvider(),
                         results_dir=tmp_path, run_id="jr",
                         log=lambda *a, **k: None)
    judgments, judge_usage = judge_run(run.run_dir, tasks,
                                       offline_judge_model(tasks),
                                       log=lambda *a, **k: None)

    assert len(judgments) == 2
    assert all(j.pairwise_winner == "supervisor" for j in judgments)
    assert judge_usage["n_llm_calls"] == 8  # 4 judge calls per task

    saved = load_judgments(run.run_dir)
    assert len(saved["judgments"]) == 2
    assert saved["judgments"][0]["rubric_scores"]["supervisor"]["mean"] == 8.0
