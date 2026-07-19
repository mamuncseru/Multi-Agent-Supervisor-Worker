"""Phase 1 tests: scripted model, usage tracking, pricing, tracing."""

from pathlib import Path

from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from multi_agent_system.llm import (
    ScriptedChatModel,
    message_text,
    model_id,
    tracked_invoke,
    tracked_structured,
)
from multi_agent_system.metrics import LLMCall, UsageTracker, pricing_for
from multi_agent_system.tracing import Trace, read_trace


class Decision(BaseModel):
    verdict: str
    feedback: str


def test_scripted_model_replays_in_order():
    model = ScriptedChatModel(script=["first", "second"])
    assert message_text(model.invoke([HumanMessage("hi")])) == "first"
    assert message_text(model.invoke([HumanMessage("hi")])) == "second"


def test_scripted_model_attaches_usage():
    model = ScriptedChatModel(script=["some answer text"])
    msg = model.invoke([HumanMessage("a question that has some length")])
    assert msg.usage_metadata["input_tokens"] > 0
    assert msg.usage_metadata["output_tokens"] > 0


def test_scripted_model_exhaustion_raises():
    model = ScriptedChatModel(script=[])
    try:
        model.invoke([HumanMessage("hi")])
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass


def test_structured_output_parses_dict():
    model = ScriptedChatModel(
        script=[{"verdict": "approve", "feedback": "looks good"}]
    )
    runnable = model.with_structured_output(Decision)
    decision = runnable.invoke([HumanMessage("judge this")])
    assert decision.verdict == "approve"


def test_tracked_invoke_records_call():
    model = ScriptedChatModel(script=["hello"])
    tracker = UsageTracker()
    tracked_invoke(model, [HumanMessage("hi")], label="baseline", tracker=tracker)
    assert len(tracker.calls) == 1
    assert tracker.calls[0].label == "baseline"
    assert tracker.total_output_tokens > 0


def test_tracked_structured_records_call():
    model = ScriptedChatModel(script=[{"verdict": "revise", "feedback": "add cites"}])
    tracker = UsageTracker()
    decision = tracked_structured(
        model, Decision, [HumanMessage("judge")], label="critic", tracker=tracker
    )
    assert decision.verdict == "revise"
    assert tracker.calls[0].label == "critic"
    assert tracker.calls[0].input_tokens > 0


def test_cost_math_opus():
    call = LLMCall(label="x", model="claude-opus-4-8",
                   input_tokens=1_000_000, output_tokens=1_000_000)
    assert abs(call.cost_usd - 30.0) < 1e-9


def test_cost_math_with_cache():
    # 1M input of which 500K cache-read: 500K*$5 + 500K*$0.50 + 0 output
    call = LLMCall(label="x", model="claude-opus-4-8",
                   input_tokens=1_000_000, cache_read_tokens=500_000)
    assert abs(call.cost_usd - (2.5 + 0.25)) < 1e-9


def test_pricing_prefix_match():
    assert pricing_for("claude-haiku-4-5-20251001") == pricing_for("claude-haiku-4-5")
    assert pricing_for("no-such-model") is None


def test_tracker_totals():
    tracker = UsageTracker()
    tracker.calls.append(LLMCall(label="a", model="claude-opus-4-8",
                                 input_tokens=100, output_tokens=10))
    tracker.calls.append(LLMCall(label="b", model="claude-opus-4-8",
                                 input_tokens=200, output_tokens=20))
    summary = tracker.summary()
    assert summary["input_tokens"] == 300
    assert summary["output_tokens"] == 30
    assert summary["n_llm_calls"] == 2


def test_trace_roundtrip(tmp_path: Path):
    trace = Trace(tmp_path / "run" / "trace.jsonl")
    trace.event("node", name="planner")
    trace.event("llm_call", label="writer", cost_usd=0.01)
    events = read_trace(tmp_path / "run" / "trace.jsonl")
    assert [e["type"] for e in events] == ["node", "llm_call"]
    assert events[1]["label"] == "writer"


def test_model_id_scripted():
    assert model_id(ScriptedChatModel(script=[])) == "scripted"
