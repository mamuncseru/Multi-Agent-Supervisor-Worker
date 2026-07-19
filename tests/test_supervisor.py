"""Phase 4 tests: supervisor-worker graph end-to-end with scripted models."""

from multi_agent_system.config import Config
from multi_agent_system.llm import ScriptedChatModel
from multi_agent_system.supervisor import (
    Plan,
    Subtask,
    _normalize_plan,
    run_supervisor,
)
from multi_agent_system.tasks import get_task


def make_models(script):
    """One shared scripted model for every role (calls are sequential)."""
    model = ScriptedChatModel(script=script)
    return model, {role: model for role in
                   ("planner", "researcher", "writer", "critic")}


PLAN_TWO_RESEARCHERS = {
    "subtasks": [
        {"worker": "researcher", "brief": "R1: dig into the handshake steps"},
        {"worker": "researcher", "brief": "R2: dig into failure modes"},
        {"worker": "writer", "brief": "Write the explainer, ~800 words"},
    ]
}

PLAN_WRITER_ONLY = {
    "subtasks": [{"worker": "writer", "brief": "Rewrite the memo plainly"}]
}


def test_happy_path_two_researchers():
    task = get_task("t01_tls_explainer")
    _, models = make_models([
        PLAN_TWO_RESEARCHERS,
        "notes about handshake",
        "notes about failures",
        "the polished draft",
        {"verdict": "approve", "feedback": "meets every requirement"},
    ])
    result = run_supervisor(task, models, Config())

    assert result.output == "the polished draft"
    assert result.n_revisions == 0
    assert result.critic_verdict == "approve"
    assert [c["label"] for c in result.usage["calls"]] == [
        "planner", "researcher_1", "researcher_2", "writer", "critic",
    ]
    assert [s["worker"] for s in result.plan] == [
        "researcher", "researcher", "writer",
    ]


def test_revision_loop_feeds_feedback_to_writer():
    task = get_task("t10_memo_rewrite")
    model, models = make_models([
        PLAN_WRITER_ONLY,
        "draft v1",
        {"verdict": "revise", "feedback": "you dropped the March 15 deadline"},
        "draft v2",
        {"verdict": "approve", "feedback": "fixed"},
    ])
    result = run_supervisor(task, models, Config())

    assert result.output == "draft v2"
    assert result.n_revisions == 1
    assert result.critic_verdict == "approve"
    # calls: planner(0), writer(1), critic(2), writer-revision(3), critic(4)
    revision_prompt = model.received[3]
    assert "you dropped the March 15 deadline" in revision_prompt
    assert "draft v1" in revision_prompt


def test_revision_cap_forces_finalize():
    task = get_task("t06_monorepo_memo")
    _, models = make_models([
        PLAN_WRITER_ONLY,
        "draft v1",
        {"verdict": "revise", "feedback": "weak"},
        "draft v2",
        {"verdict": "revise", "feedback": "still weak"},
        "draft v3",
        {"verdict": "revise", "feedback": "nope"},
    ])
    result = run_supervisor(task, models, Config(max_revisions=2))

    assert result.output == "draft v3"
    assert result.n_revisions == 2
    assert result.critic_verdict == "revise"  # shipped at the cap, unapproved
    labels = [c["label"] for c in result.usage["calls"]]
    assert labels.count("writer") == 3
    assert labels.count("critic") == 3


def test_writer_only_plan_skips_research():
    task = get_task("t10_memo_rewrite")
    model, models = make_models([
        PLAN_WRITER_ONLY,
        "clean rewrite",
        {"verdict": "approve", "feedback": "good"},
    ])
    result = run_supervisor(task, models, Config())

    labels = [c["label"] for c in result.usage["calls"]]
    assert labels == ["planner", "writer", "critic"]
    # writer prompt should not carry an empty research-notes section
    assert "Research notes from the research team" not in model.received[1]


def test_context_isolation():
    task = get_task("t04_press_release_brief")  # contains 'Northfield' source
    model, models = make_models([
        {"subtasks": [
            {"worker": "researcher", "brief": "R brief: summarization tactics"},
            {"worker": "writer", "brief": "Write the brief per the task"},
        ]},
        "research notes",
        "the exec brief",
        {"verdict": "approve", "feedback": "ok"},
    ])
    run_supervisor(task, models, Config())

    planner_in, researcher_in, writer_in, critic_in = model.received
    # The researcher sees only its brief — not the task or other briefs.
    assert "R brief: summarization tactics" in researcher_in
    assert "Northfield" not in researcher_in
    assert "Write the brief per the task" not in researcher_in
    # The writer and critic do see the task, plus their own artifacts.
    assert "Northfield" in writer_in
    assert "research notes" in writer_in
    assert "Northfield" in critic_in and "the exec brief" in critic_in
    # The critic never sees the research notes or briefs — only task + draft.
    assert "research notes" not in critic_in


def test_normalize_plan_adds_missing_writer_and_caps_research():
    plan = Plan(subtasks=[
        Subtask(worker="researcher", brief=f"r{i}") for i in range(5)
    ])
    normalized = _normalize_plan(plan)
    workers = [s["worker"] for s in normalized]
    assert workers == ["researcher"] * 3 + ["writer"]
    assert normalized[-1]["brief"]  # default writer brief injected


def test_supervisor_result_serializable():
    task = get_task("t02_db_comparison")
    _, models = make_models([
        PLAN_WRITER_ONLY,
        "recommendation doc",
        {"verdict": "approve", "feedback": "solid"},
    ])
    d = run_supervisor(task, models, Config()).as_dict()
    assert d["system"] == "supervisor"
    assert d["critic_verdict"] == "approve"
    assert d["usage"]["n_llm_calls"] == 3
