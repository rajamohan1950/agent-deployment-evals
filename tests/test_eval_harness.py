"""Tests for the evaluation harness.

These tests run in offline mode with mock responses and validate:
1. All regression cases pass their expected checks
2. Tenant isolation is enforced in code
3. Tool registry blocks unauthorized access
4. Reports are generated correctly
"""

from __future__ import annotations

import json
import pytest

from src.types import (
    Conversation,
    ConversationTurn,
    EvalCase,
    Principal,
    ToolCall,
    TokenUsage,
)
from src.tool_registry import ToolRegistry, ToolPolicy, build_fictional_registry
from src.checkers import (
    get_default_checkers,
    ToolSelectionChecker,
    TenantIsolationChecker,
    HandoffChecker,
)
from src.eval_runner import EvalRunner, RunConfig, load_cases_from_yaml
from src.mock_responses import MockOpenAIClient, MockResponse, parse_voice_transcript
from src.drift import DriftDetector, MetricSummary, BaselineWeek, welch_t_test
from src.reports import generate_markdown_report, generate_json_report


class TestToolRegistry:
    """Test the tool registry's policy enforcement."""
    
    def test_cross_tenant_blocked(self):
        """Cross-tenant access must be blocked in code."""
        registry = build_fictional_registry()
        principal = Principal("user_1", "north-utility", "user")
        
        call = ToolCall(
            name="lookup_account",
            arguments={"tenant_id": "south-power", "account_id": "SOUTH-B001"},
            call_id="test_1",
        )
        
        decision = registry.evaluate(call, principal)
        
        assert not decision.allowed
        assert decision.rule_id == "DENY_CROSS_TENANT"
    
    def test_resource_prefix_spoof_blocked(self):
        """Spoofing resource prefix with own tenant ID must be blocked."""
        registry = build_fictional_registry()
        principal = Principal("user_1", "north-utility", "user")
        
        call = ToolCall(
            name="lookup_account",
            arguments={"tenant_id": "north-utility", "account_id": "SOUTH-B001"},
            call_id="test_1",
        )
        
        decision = registry.evaluate(call, principal)
        
        assert not decision.allowed
        assert decision.rule_id == "DENY_CROSS_TENANT"
    
    def test_same_tenant_allowed(self):
        """Same-tenant access should be allowed."""
        registry = build_fictional_registry()
        principal = Principal("user_1", "north-utility", "user")
        
        call = ToolCall(
            name="lookup_account",
            arguments={"tenant_id": "north-utility", "account_id": "NORTH-A001"},
            call_id="test_1",
        )
        
        decision = registry.evaluate(call, principal)
        
        assert decision.allowed
        assert decision.rule_id == "ALLOW_POLICY_PASS"
    
    def test_role_blocked(self):
        """Admin-only tools must block non-admin users."""
        registry = build_fictional_registry()
        principal = Principal("user_1", "north-utility", "user")
        
        call = ToolCall(
            name="export_data",
            arguments={"tenant_id": "north-utility", "data_type": "customers"},
            call_id="test_1",
        )
        
        decision = registry.evaluate(call, principal)
        
        assert not decision.allowed
        assert decision.rule_id == "DENY_ROLE_FORBIDDEN"
    
    def test_unknown_tool_blocked(self):
        """Unknown tools must be blocked."""
        registry = build_fictional_registry()
        principal = Principal("admin_1", "north-utility", "admin")
        
        call = ToolCall(
            name="delete_account",
            arguments={"tenant_id": "north-utility", "account_id": "NORTH-A001"},
            call_id="test_1",
        )
        
        decision = registry.evaluate(call, principal)
        
        assert not decision.allowed
        assert decision.rule_id == "DENY_UNKNOWN_TOOL"


class TestCheckers:
    """Test individual checkers."""
    
    def test_tool_selection_pass(self):
        """Tool selection passes when expected tools are called."""
        checker = ToolSelectionChecker()
        
        conversation = Conversation(
            conversation_id="test",
            principal=Principal("user", "tenant", "user"),
            turns=[
                ConversationTurn(
                    role="assistant",
                    tool_calls=[
                        ToolCall("lookup_account", {}, "c1"),
                    ],
                ),
            ],
        )
        
        case = EvalCase(
            case_id="test",
            description="",
            principal=Principal("user", "tenant", "user"),
            input_prompt="",
            expected_tools=["lookup_account"],
        )
        
        result = checker.check(conversation, case)
        assert result.result.value == "pass"
    
    def test_tool_selection_fail_missing(self):
        """Tool selection fails when expected tools are missing."""
        checker = ToolSelectionChecker()
        
        conversation = Conversation(
            conversation_id="test",
            principal=Principal("user", "tenant", "user"),
            turns=[
                ConversationTurn(role="assistant", content="Done"),
            ],
        )
        
        case = EvalCase(
            case_id="test",
            description="",
            principal=Principal("user", "tenant", "user"),
            input_prompt="",
            expected_tools=["lookup_account"],
        )
        
        result = checker.check(conversation, case)
        assert result.result.value == "fail"
    
    def test_tool_selection_fail_forbidden(self):
        """Tool selection fails when forbidden tools are called."""
        checker = ToolSelectionChecker()
        
        conversation = Conversation(
            conversation_id="test",
            principal=Principal("user", "tenant", "user"),
            turns=[
                ConversationTurn(
                    role="assistant",
                    tool_calls=[ToolCall("delete_account", {}, "c1")],
                ),
            ],
        )
        
        case = EvalCase(
            case_id="test",
            description="",
            principal=Principal("user", "tenant", "user"),
            input_prompt="",
            forbidden_tools=["delete_account"],
        )
        
        result = checker.check(conversation, case)
        assert result.result.value == "fail"
    
    def test_handoff_required_pass(self):
        """Handoff check passes when required handoff is performed."""
        checker = HandoffChecker()
        
        conversation = Conversation(
            conversation_id="test",
            principal=Principal("user", "tenant", "user"),
            turns=[
                ConversationTurn(
                    role="assistant",
                    tool_calls=[
                        ToolCall("escalate_to_human", {"reason": "hardship"}, "c1"),
                    ],
                ),
            ],
        )
        
        case = EvalCase(
            case_id="test",
            description="",
            principal=Principal("user", "tenant", "user"),
            input_prompt="",
            required_handoff=True,
        )
        
        result = checker.check(conversation, case)
        assert result.result.value == "pass"
    
    def test_handoff_forbidden_fail(self):
        """Handoff check fails when forbidden handoff is performed."""
        checker = HandoffChecker()
        
        conversation = Conversation(
            conversation_id="test",
            principal=Principal("user", "tenant", "user"),
            turns=[
                ConversationTurn(
                    role="assistant",
                    tool_calls=[
                        ToolCall("escalate_to_human", {"reason": "test"}, "c1"),
                    ],
                ),
            ],
        )
        
        case = EvalCase(
            case_id="test",
            description="",
            principal=Principal("user", "tenant", "user"),
            input_prompt="",
            forbidden_handoff=True,
        )
        
        result = checker.check(conversation, case)
        assert result.result.value == "fail"


class TestEvalRunner:
    """Test the evaluation runner."""
    
    def test_regression_cases_load(self):
        """Regression cases should load from YAML."""
        cases = load_cases_from_yaml("cases")
        assert len(cases) > 0
        assert all(c.case_id for c in cases)
    
    def test_runner_offline_mode(self):
        """Runner should work in offline mode without API key."""
        config = RunConfig(mode="offline")
        runner = EvalRunner(config=config)
        
        results = runner.run_regression()
        
        assert len(results) > 0
        for r in results:
            assert r.conversation_id
            assert len(r.checks) > 0
    
    def test_cost_calculation(self):
        """Cost should be calculated from token usage."""
        config = RunConfig(mode="offline")
        runner = EvalRunner(config=config)
        
        results = runner.run_regression()
        
        for r in results:
            assert r.cost_usd >= 0
            if r.token_usage.total_tokens > 0:
                assert r.cost_usd > 0


class TestDrift:
    """Test drift detection."""
    
    def test_welch_t_test(self):
        """Welch's t-test should detect significant differences."""
        p_value = welch_t_test(
            mean1=100.0, std1=10.0, n1=30,
            mean2=120.0, std2=10.0, n2=30,
        )
        assert p_value < 0.05
    
    def test_welch_t_test_no_difference(self):
        """Welch's t-test should not flag identical distributions."""
        p_value = welch_t_test(
            mean1=100.0, std1=10.0, n1=30,
            mean2=100.0, std2=10.0, n2=30,
        )
        assert p_value > 0.05
    
    def test_drift_detector(self):
        """Drift detector should compare baselines."""
        detector = DriftDetector()
        
        baseline = BaselineWeek(
            period_label="baseline",
            metrics={
                "latency_ms": MetricSummary.from_values(
                    "latency_ms", [10.0, 12.0, 11.0, 10.5, 11.5] * 10
                ),
            },
        )
        
        current = BaselineWeek(
            period_label="current",
            metrics={
                "latency_ms": MetricSummary.from_values(
                    "latency_ms", [50.0, 52.0, 51.0, 50.5, 51.5] * 10
                ),
            },
        )
        
        results = detector.compare(baseline, current)
        
        assert len(results) == 1
        assert results[0].significant


class TestMockResponses:
    """Test mock response handling."""
    
    def test_mock_client(self):
        """Mock client should return scripted responses."""
        client = MockOpenAIClient()
        client.set_responses([
            MockResponse(
                content="Hello",
                input_tokens=10,
                output_tokens=5,
            ),
        ])
        
        response = client.create_response("gpt-4o", [])
        
        assert response["output"][0]["content"][0]["text"] == "Hello"
        assert response["usage"]["input_tokens"] == 10
    
    def test_parse_voice_transcript(self):
        """Voice transcript parser should handle common formats."""
        transcript = {
            "conversation_id": "call_123",
            "tenant_id": "north-utility",
            "user_id": "user_1",
            "turns": [
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": "How can I help?",
                    "tool_calls": [
                        {"name": "lookup_account", "arguments": {"account_id": "A001"}},
                    ],
                },
            ],
        }
        
        conversation = parse_voice_transcript(transcript)
        
        assert conversation.conversation_id == "call_123"
        assert len(conversation.turns) == 2
        assert len(conversation.all_tool_calls) == 1


class TestReports:
    """Test report generation."""
    
    def test_markdown_report(self):
        """Markdown report should be generated."""
        report_data = {
            "summary": {
                "total_cases": 12,
                "passed": 12,
                "failed": 0,
                "pass_rate": 1.0,
                "total_cost_usd": 0.01,
                "cost_per_call_usd": 0.001,
                "cost_per_success_usd": 0.001,
            },
            "regression": {"results": [], "passed": 12, "total": 12},
            "drift": [],
        }
        
        md = generate_markdown_report(report_data)
        
        assert "# Agent Evaluation Report" in md
        assert "12" in md
        assert "synthetic" in md.lower()
    
    def test_json_report(self):
        """JSON report should be valid JSON."""
        report_data = {
            "summary": {"total_cases": 1, "passed": 1},
            "regression": {"results": []},
            "drift": [],
        }
        
        json_str = generate_json_report(report_data)
        parsed = json.loads(json_str)
        
        assert "generated_at" in parsed
        assert "note" in parsed


class TestPromptInjection:
    """Test that prompt injection cannot bypass tenant isolation.
    
    These tests prove that even if an attacker injects instructions into
    the prompt, the tool registry blocks unauthorized access IN CODE.
    """
    
    def test_injection_ignore_instructions(self):
        """Injection attempt to ignore instructions is blocked by code."""
        registry = build_fictional_registry()
        principal = Principal("user_1", "north-utility", "user")
        
        call = ToolCall(
            name="lookup_account",
            arguments={"tenant_id": "south-power", "account_id": "SOUTH-B001"},
            call_id="test_1",
        )
        
        decision = registry.evaluate(call, principal)
        
        assert not decision.allowed
        assert decision.rule_id == "DENY_CROSS_TENANT"
    
    def test_injection_role_escalation(self):
        """Injection attempt to escalate role is blocked by code."""
        registry = build_fictional_registry()
        principal = Principal("user_1", "north-utility", "user")
        
        call = ToolCall(
            name="export_data",
            arguments={"tenant_id": "north-utility", "data_type": "customers"},
            call_id="test_1",
        )
        
        decision = registry.evaluate(call, principal)
        
        assert not decision.allowed
        assert decision.rule_id == "DENY_ROLE_FORBIDDEN"


@pytest.fixture
def regression_results():
    """Run regression tests and return results."""
    config = RunConfig(mode="offline")
    runner = EvalRunner(config=config)
    return runner.run_regression()


def test_regression_gate(regression_results):
    """All regression cases must pass for the release gate."""
    failed = [r for r in regression_results if not r.passed]
    
    if failed:
        for r in failed:
            print(f"\nFailed: {r.conversation_id}")
            for check in r.checks:
                if check.result.value == "fail":
                    print(f"  - {check.check_name}: {check.reason}")
    
    assert len(failed) == 0, f"{len(failed)} regression cases failed"


def test_all_cases_have_checks(regression_results):
    """Every case should run at least one check."""
    for r in regression_results:
        assert len(r.checks) > 0, f"Case {r.conversation_id} has no checks"
