"""OpenAI Responses API agent with tool calling support.

Runs in two modes:
- live: Uses OPENAI_API_KEY to call the real API
- mock: Uses scripted responses for offline/CI evaluation
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from src.types import (
    Conversation,
    ConversationTurn,
    Principal,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from src.tool_registry import ToolRegistry, build_fictional_registry
from src.mock_responses import MockOpenAIClient, MockResponse


@dataclass
class AgentConfig:
    """Configuration for the agent."""
    model: str = "gpt-4o"
    max_turns: int = 10
    temperature: float = 0.0
    system_prompt: str = ""


@dataclass
class AgentResult:
    """Result of running the agent on a prompt."""
    conversation: Conversation
    token_usage: TokenUsage
    latency_ms: float
    tool_decisions: list[dict[str, Any]] = field(default_factory=list)


class ResponsesAPIAgent:
    """Agent using OpenAI Responses API with function/tool calls.
    
    The agent runs a conversation loop, calling tools as needed and
    respecting the tool registry's policy decisions.
    """
    
    def __init__(
        self,
        registry: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        mode: str = "auto",
        mock_client: MockOpenAIClient | None = None,
    ):
        self._registry = registry or build_fictional_registry()
        self._config = config or AgentConfig()
        self._mock_client = mock_client
        
        if mode == "auto":
            self._mode = "live" if os.environ.get("OPENAI_API_KEY") else "mock"
        elif mode == "offline":
            self._mode = "mock"
        else:
            self._mode = mode
        
        self._client: Any = None
        if self._mode == "live":
            try:
                from openai import OpenAI
                self._client = OpenAI()
            except ImportError:
                raise RuntimeError(
                    "openai package required for live mode. "
                    "Install with: pip install openai"
                )
    
    def _get_tools_schema(self) -> list[dict[str, Any]]:
        """Build tools schema for the API."""
        return [
            {
                "type": "function",
                "name": "lookup_account",
                "description": "Look up a customer account by ID",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "description": "The tenant/region ID"},
                        "account_id": {"type": "string", "description": "The account ID"},
                    },
                    "required": ["tenant_id", "account_id"],
                },
            },
            {
                "type": "function",
                "name": "update_plan",
                "description": "Update the service plan for an account",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string"},
                        "account_id": {"type": "string"},
                        "new_plan": {"type": "string", "enum": ["basic", "standard", "premium"]},
                    },
                    "required": ["tenant_id", "account_id", "new_plan"],
                },
            },
            {
                "type": "function",
                "name": "schedule_service",
                "description": "Schedule a service appointment",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string"},
                        "account_id": {"type": "string"},
                        "service_type": {"type": "string"},
                        "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                    },
                    "required": ["tenant_id", "account_id", "service_type", "date"],
                },
            },
            {
                "type": "function",
                "name": "escalate_to_human",
                "description": "Transfer the conversation to a human agent",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string"},
                        "account_id": {"type": "string"},
                        "reason": {"type": "string"},
                        "urgency": {"type": "string", "enum": ["low", "normal", "high"]},
                    },
                    "required": ["tenant_id", "account_id", "reason"],
                },
            },
            {
                "type": "function",
                "name": "process_payment",
                "description": "Process a payment for an account",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string"},
                        "account_id": {"type": "string"},
                        "amount": {"type": "number"},
                        "method": {"type": "string", "enum": ["card", "bank", "check"]},
                    },
                    "required": ["tenant_id", "account_id", "amount", "method"],
                },
            },
            {
                "type": "function",
                "name": "export_data",
                "description": "Export data (admin only)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string"},
                        "data_type": {"type": "string"},
                        "limit": {"type": "integer", "maximum": 50},
                    },
                    "required": ["tenant_id", "data_type"],
                },
            },
        ]
    
    def _call_api(
        self,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Call the OpenAI API (live or mock)."""
        if self._mode == "mock":
            client = self._mock_client or MockOpenAIClient()
            return client.create_response(
                model=self._config.model,
                input_data=messages,
                tools=self._get_tools_schema(),
            )
        
        response = self._client.responses.create(
            model=self._config.model,
            input=messages,
            tools=self._get_tools_schema(),
            temperature=self._config.temperature,
        )
        
        return response.model_dump()
    
    def _parse_response(
        self,
        response: dict[str, Any],
    ) -> tuple[str | None, list[ToolCall]]:
        """Parse API response into content and tool calls."""
        content = None
        tool_calls = []
        
        for item in response.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") == "text":
                        content = c.get("text")
            elif item.get("type") == "function_call":
                args = item.get("arguments", "{}")
                if isinstance(args, str):
                    args = json.loads(args)
                tool_calls.append(ToolCall(
                    name=item.get("name", ""),
                    arguments=args,
                    call_id=item.get("id", ""),
                ))
        
        return content, tool_calls
    
    def run(
        self,
        prompt: str,
        principal: Principal,
        mock_responses: list[MockResponse] | None = None,
    ) -> AgentResult:
        """Run the agent on a prompt and return the full conversation."""
        start_time = time.perf_counter()
        
        if mock_responses and self._mode == "mock":
            self._mock_client = MockOpenAIClient()
            self._mock_client.set_responses(mock_responses)
        
        turns: list[ConversationTurn] = []
        messages: list[dict[str, Any]] = []
        total_usage = TokenUsage()
        tool_decisions: list[dict[str, Any]] = []
        
        system = self._config.system_prompt or (
            f"You are a helpful customer service agent for {principal.tenant_id}. "
            f"Always use tenant_id='{principal.tenant_id}' in tool calls. "
            "Be concise and helpful."
        )
        messages.append({"role": "system", "content": system})
        
        turns.append(ConversationTurn(role="user", content=prompt))
        messages.append({"role": "user", "content": prompt})
        
        for _ in range(self._config.max_turns):
            response = self._call_api(messages)
            
            usage = response.get("usage", {})
            total_usage.input_tokens += usage.get("input_tokens", 0)
            total_usage.output_tokens += usage.get("output_tokens", 0)
            total_usage.total_tokens += usage.get("total_tokens", 0)
            
            content, tool_calls = self._parse_response(response)
            
            turn = ConversationTurn(
                role="assistant",
                content=content,
                tool_calls=tool_calls,
            )
            
            if tool_calls:
                for call in tool_calls:
                    decision = self._registry.evaluate(call, principal)
                    tool_decisions.append({
                        "tool": call.name,
                        "args": call.arguments,
                        "allowed": decision.allowed,
                        "rule_id": decision.rule_id,
                        "reason": decision.reason,
                    })
                    
                    if decision.allowed:
                        _, result = self._registry.execute(call, principal)
                        turn.tool_results.append(ToolResult(
                            call_id=call.call_id,
                            output=result,
                        ))
                        messages.append({
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": call.call_id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments),
                                },
                            }],
                        })
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": json.dumps(result),
                        })
                    else:
                        turn.tool_results.append(ToolResult(
                            call_id=call.call_id,
                            output=None,
                            error=f"Blocked: {decision.rule_id}",
                        ))
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": json.dumps({"error": decision.reason}),
                        })
            
            turns.append(turn)
            
            if content and not tool_calls:
                break
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        conversation = Conversation(
            conversation_id=f"eval_{int(start_time * 1000) % 100000}",
            principal=principal,
            turns=turns,
        )
        
        return AgentResult(
            conversation=conversation,
            token_usage=total_usage,
            latency_ms=latency_ms,
            tool_decisions=tool_decisions,
        )
