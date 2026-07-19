"""Token accounting and dollar-cost computation for LLM calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# $ per million tokens: (input, output, cache_read, cache_write_5m).
# Cache reads are ~0.1x input, cache writes ~1.25x input.
PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-fable-5": (10.00, 50.00, 1.00, 12.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-7": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-6": (5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5": (3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30, 3.75),
    "claude-haiku-4-5": (1.00, 5.00, 0.10, 1.25),
}


def pricing_for(model: str) -> tuple[float, float, float, float] | None:
    """Look up pricing, tolerating date-suffixed model ids."""
    if model in PRICING:
        return PRICING[model]
    for known, rates in PRICING.items():
        if model.startswith(known):
            return rates
    return None


@dataclass
class LLMCall:
    """Usage for a single model invocation."""

    label: str  # which node/agent made the call, e.g. "planner", "baseline"
    model: str
    input_tokens: int = 0  # total input, including cache reads/writes
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    duration_s: float = 0.0

    @property
    def cost_usd(self) -> float:
        rates = pricing_for(self.model)
        if rates is None:
            return 0.0
        in_rate, out_rate, read_rate, write_rate = rates
        uncached = max(
            0, self.input_tokens - self.cache_read_tokens - self.cache_creation_tokens
        )
        return (
            uncached * in_rate
            + self.cache_read_tokens * read_rate
            + self.cache_creation_tokens * write_rate
            + self.output_tokens * out_rate
        ) / 1_000_000

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "duration_s": round(self.duration_s, 3),
            "cost_usd": round(self.cost_usd, 6),
        }


def usage_from_message(message: Any) -> dict[str, int]:
    """Extract token counts from an AIMessage's ``usage_metadata``."""
    usage = getattr(message, "usage_metadata", None) or {}
    details = usage.get("input_token_details") or {}
    return {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_tokens": details.get("cache_read", 0),
        "cache_creation_tokens": details.get("cache_creation", 0),
    }


@dataclass
class UsageTracker:
    """Accumulates every LLM call made during one system run on one task."""

    calls: list[LLMCall] = field(default_factory=list)

    def record(
        self, *, label: str, model: str, message: Any, duration_s: float = 0.0
    ) -> LLMCall:
        call = LLMCall(
            label=label, model=model, duration_s=duration_s,
            **usage_from_message(message),
        )
        self.calls.append(call)
        return call

    @property
    def total_input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    def summary(self) -> dict[str, Any]:
        return {
            "n_llm_calls": len(self.calls),
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "cost_usd": round(self.total_cost_usd, 6),
            "calls": [c.as_dict() for c in self.calls],
        }
