"""Model construction and tracked invocation.

Live runs use ``ChatAnthropic``; offline runs (tests, demo) use
``ScriptedChatModel``, which replays canned responses and synthesizes
``usage_metadata`` so the whole metrics pipeline is exercised without a key.
"""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda

from .config import Config
from .metrics import UsageTracker
from .tracing import Trace


def make_chat_model(config: Config, *, model: str | None = None,
                    max_tokens: int | None = None) -> BaseChatModel:
    """Build the live Anthropic chat model (requires ANTHROPIC_API_KEY)."""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=model or config.model,
        max_tokens=max_tokens or config.max_tokens,
    )


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _messages_text(messages: Sequence[BaseMessage]) -> str:
    return "\n".join(str(m.content) for m in messages)


def _synthetic_usage(messages: Sequence[BaseMessage], output_text: str) -> dict:
    input_tokens = _estimate_tokens(_messages_text(messages))
    output_tokens = _estimate_tokens(output_text)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_token_details": {"cache_read": 0, "cache_creation": 0},
    }


class ScriptedChatModel(BaseChatModel):
    """Replays a fixed script of responses, in order.

    Script items:
      * ``str`` — returned as plain ``AIMessage`` text by ``invoke``.
      * ``dict`` — consumed by ``with_structured_output(schema)`` and
        validated into ``schema``.
    """

    script: list[Any]
    model: str = "scripted"
    received: list[str] = []  # prompt text of each call, for test assertions

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _pop(self) -> Any:
        if not self.script:
            raise RuntimeError("ScriptedChatModel ran out of scripted responses")
        return self.script.pop(0)

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.received.append(_messages_text(messages))
        item = self._pop()
        if not isinstance(item, str):
            raise TypeError(
                f"expected a str script item for a plain invoke, got {type(item)}"
            )
        message = AIMessage(content=item,
                            usage_metadata=_synthetic_usage(messages, item))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(self, schema: Any, *, include_raw: bool = False,
                               **kwargs: Any) -> Runnable:
        def run(messages: Any) -> Any:
            if not isinstance(messages, list):
                messages = [messages]
            self.received.append(_messages_text(messages))
            item = self._pop()
            if isinstance(item, dict):
                parsed = schema.model_validate(item)
                raw_text = json.dumps(item)
            elif isinstance(item, schema):
                parsed = item
                raw_text = item.model_dump_json()
            else:
                raise TypeError(
                    f"expected a dict/{schema.__name__} script item for a "
                    f"structured call, got {type(item)}"
                )
            raw = AIMessage(content=raw_text,
                            usage_metadata=_synthetic_usage(messages, raw_text))
            if include_raw:
                return {"raw": raw, "parsed": parsed, "parsing_error": None}
            return parsed

        return RunnableLambda(run)


def model_id(model: BaseChatModel) -> str:
    for attr in ("model", "model_name"):
        value = getattr(model, attr, None)
        if isinstance(value, str):
            return value
    return model._llm_type


def message_text(message: BaseMessage) -> str:
    """Plain-text content of a message (handles content-block lists)."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def tracked_invoke(model: BaseChatModel, messages: Sequence[BaseMessage], *,
                   label: str, tracker: UsageTracker,
                   trace: Trace | None = None) -> AIMessage:
    """Invoke a model, recording usage/cost/latency under ``label``."""
    start = time.perf_counter()
    response = model.invoke(list(messages))
    duration = time.perf_counter() - start
    call = tracker.record(label=label, model=model_id(model), message=response,
                          duration_s=duration)
    if trace is not None:
        trace.event("llm_call", **call.as_dict())
    return response


def tracked_structured(model: BaseChatModel, schema: Any,
                       messages: Sequence[BaseMessage], *, label: str,
                       tracker: UsageTracker,
                       trace: Trace | None = None) -> Any:
    """Structured-output invoke with the same usage tracking as above."""
    runnable = model.with_structured_output(schema, include_raw=True)
    start = time.perf_counter()
    result = runnable.invoke(list(messages))
    duration = time.perf_counter() - start
    call = tracker.record(label=label, model=model_id(model),
                          message=result["raw"], duration_s=duration)
    if trace is not None:
        trace.event("llm_call", **call.as_dict())
    if result.get("parsing_error") is not None or result["parsed"] is None:
        raise ValueError(
            f"{label}: structured output failed to parse: "
            f"{result.get('parsing_error')}"
        )
    return result["parsed"]
