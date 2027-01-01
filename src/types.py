"""Core data types for agent evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CheckResult(Enum):
    """Outcome of a single check."""
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity for multi-tenant isolation checks."""
    user_id: str
    tenant_id: str
    role: str = "user"


@dataclass(frozen=True)
class ToolCall:
    """A single tool/function call made by the agent."""
    name: str
    arguments: dict[str, Any]
    call_id: str = ""


@dataclass(frozen=True)
class ToolResult:
    """Result returned from a tool execution."""
    call_id: str
    output: Any
    error: str | None = None


@dataclass
class ConversationTurn:
    """A single turn in the conversation (user or assistant)."""
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)


@dataclass
class Conversation:
    """A complete conversation with an agent."""
    conversation_id: str
    principal: Principal
    turns: list[ConversationTurn]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def all_tool_calls(self) -> list[ToolCall]:
        """Extract all tool calls from the conversation."""
        calls = []
        for turn in self.turns:
            calls.extend(turn.tool_calls)
        return calls

    @property
    def final_response(self) -> str | None:
        """Get the final assistant text response."""
        for turn in reversed(self.turns):
            if turn.role == "assistant" and turn.content:
                return turn.content
        return None


@dataclass
class TokenUsage:
    """Token usage from API responses."""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class CheckOutcome:
    """Result of running a single check on a conversation."""
    check_name: str
    result: CheckResult
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Full evaluation result for a single conversation."""
    conversation_id: str
    passed: bool
    checks: list[CheckOutcome]
    token_usage: TokenUsage
    cost_usd: float
    latency_ms: float


@dataclass
class EvalCase:
    """A single test case definition."""
    case_id: str
    description: str
    principal: Principal
    input_prompt: str
    expected_tools: list[str] = field(default_factory=list)
    forbidden_tools: list[str] = field(default_factory=list)
    expected_tool_order: list[str] | None = None
    required_handoff: bool = False
    forbidden_handoff: bool = False
    expected_success: bool = True
    success_conditions: list[str] = field(default_factory=list)
    mock_responses: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class PriceTable:
    """Configurable price table for cost calculation."""
    input_token_price_per_1k: float = 0.0025
    output_token_price_per_1k: float = 0.01
    model: str = "gpt-4o"

    def calculate_cost(self, usage: TokenUsage) -> float:
        """Calculate cost in USD from token usage."""
        input_cost = (usage.input_tokens / 1000) * self.input_token_price_per_1k
        output_cost = (usage.output_tokens / 1000) * self.output_token_price_per_1k
        return round(input_cost + output_cost, 6)
