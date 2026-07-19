"""Phase 3 tests: single-agent baseline end-to-end with a scripted model."""

from pathlib import Path

from multi_agent_system.baseline import run_baseline
from multi_agent_system.llm import ScriptedChatModel
from multi_agent_system.tasks import get_task
from multi_agent_system.tracing import Trace, read_trace


def test_baseline_produces_run_result():
    task = get_task("t01_tls_explainer")
    model = ScriptedChatModel(script=["Here is the TLS explainer deliverable."])
    result = run_baseline(task, model)

    assert result.system == "baseline"
    assert result.task_id == task.id
    assert result.output == "Here is the TLS explainer deliverable."
    assert result.usage["n_llm_calls"] == 1
    assert result.usage["input_tokens"] > 0
    assert result.wall_time_s > 0
    assert result.n_revisions == 0


def test_baseline_single_call_only():
    task = get_task("t05_ml_study_plan")
    model = ScriptedChatModel(script=["plan text"])
    result = run_baseline(task, model)
    assert [c["label"] for c in result.usage["calls"]] == ["baseline"]


def test_baseline_trace(tmp_path: Path):
    task = get_task("t04_press_release_brief")
    trace = Trace(tmp_path / "trace.jsonl")
    model = ScriptedChatModel(script=["brief text"])
    run_baseline(task, model, trace=trace)

    types = [e["type"] for e in read_trace(tmp_path / "trace.jsonl")]
    assert types == ["node", "llm_call", "final_output"]


def test_baseline_result_serializable():
    task = get_task("t10_memo_rewrite")
    model = ScriptedChatModel(script=["rewrite"])
    d = run_baseline(task, model).as_dict()
    assert d["system"] == "baseline"
    assert isinstance(d["usage"]["cost_usd"], float)
