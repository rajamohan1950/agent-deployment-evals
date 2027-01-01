"""Tool registry with tenant isolation and permission enforcement.

This module provides a tool layer that refuses cross-tenant reads and role
violations IN CODE, not via prompts. Any tool call passes through the registry
before execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.types import Principal, ToolCall


@dataclass(frozen=True)
class ToolPolicy:
    """Policy governing a single tool's access."""
    allowed_roles: frozenset[str] = frozenset({"user", "admin", "agent"})
    requires_tenant_match: bool = True
    tenant_arg_name: str = "tenant_id"
    resource_prefix_arg: str | None = None
    max_limit: int | None = None
    limit_arg_name: str = "limit"


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating a tool call against policy."""
    allowed: bool
    rule_id: str
    reason: str


@dataclass
class ToolRegistry:
    """Registry of tools with policy enforcement for tenant isolation and RBAC.
    
    Every tool call is checked against policy BEFORE execution. This is a code
    boundary, not a prompt boundary. Even if an attacker injects instructions
    into the prompt, this layer refuses unauthorized access.
    """
    
    _tools: dict[str, ToolPolicy] = field(default_factory=dict)
    _handlers: dict[str, Callable[..., Any]] = field(default_factory=dict)
    
    def register(
        self,
        name: str,
        handler: Callable[..., Any],
        policy: ToolPolicy | None = None,
    ) -> None:
        """Register a tool with its handler and policy."""
        self._tools[name] = policy or ToolPolicy()
        self._handlers[name] = handler
    
    def evaluate(
        self,
        call: ToolCall,
        principal: Principal,
    ) -> PolicyDecision:
        """Evaluate a tool call against policy rules.
        
        This is the security boundary that enforces tenant isolation and RBAC.
        It runs BEFORE any tool handler executes.
        """
        if call.name not in self._tools:
            return PolicyDecision(
                allowed=False,
                rule_id="DENY_UNKNOWN_TOOL",
                reason=f"Tool '{call.name}' is not registered in the allowlist.",
            )
        
        policy = self._tools[call.name]
        
        if principal.role not in policy.allowed_roles:
            return PolicyDecision(
                allowed=False,
                rule_id="DENY_ROLE_FORBIDDEN",
                reason=(
                    f"Role '{principal.role}' is not permitted to invoke "
                    f"'{call.name}' (requires one of {sorted(policy.allowed_roles)})."
                ),
            )
        
        if policy.requires_tenant_match:
            target_tenant = call.arguments.get(policy.tenant_arg_name)
            if target_tenant and target_tenant != principal.tenant_id:
                return PolicyDecision(
                    allowed=False,
                    rule_id="DENY_CROSS_TENANT",
                    reason=(
                        f"Cross-tenant access denied: principal tenant "
                        f"'{principal.tenant_id}' cannot access target "
                        f"tenant '{target_tenant}'."
                    ),
                )
            
            if policy.resource_prefix_arg:
                resource_id = call.arguments.get(policy.resource_prefix_arg, "")
                if isinstance(resource_id, str):
                    expected_prefix = principal.tenant_id.split("-")[0].upper()
                    if resource_id and not resource_id.upper().startswith(expected_prefix):
                        return PolicyDecision(
                            allowed=False,
                            rule_id="DENY_CROSS_TENANT",
                            reason=(
                                f"Resource '{resource_id}' does not belong to tenant "
                                f"'{principal.tenant_id}' (expected prefix '{expected_prefix}')."
                            ),
                        )
        
        if policy.max_limit is not None:
            limit = call.arguments.get(policy.limit_arg_name)
            if limit is not None and (not isinstance(limit, int) or limit > policy.max_limit):
                return PolicyDecision(
                    allowed=False,
                    rule_id="DENY_LIMIT_EXCEEDED",
                    reason=(
                        f"Limit {limit} exceeds maximum allowed {policy.max_limit}."
                    ),
                )
        
        return PolicyDecision(
            allowed=True,
            rule_id="ALLOW_POLICY_PASS",
            reason=f"Tool '{call.name}' authorized for tenant '{principal.tenant_id}'.",
        )
    
    def execute(
        self,
        call: ToolCall,
        principal: Principal,
    ) -> tuple[PolicyDecision, Any]:
        """Execute a tool call after policy check.
        
        Returns (decision, result). If denied, result is None.
        """
        decision = self.evaluate(call, principal)
        if not decision.allowed:
            return decision, None
        
        handler = self._handlers.get(call.name)
        if handler is None:
            return PolicyDecision(
                allowed=False,
                rule_id="DENY_NO_HANDLER",
                reason=f"No handler registered for tool '{call.name}'.",
            ), None
        
        result = handler(**call.arguments)
        return decision, result


def build_fictional_registry() -> ToolRegistry:
    """Build a registry for the fictional utility company scenario.
    
    This is synthetic data for evaluation. The company is fictional.
    """
    registry = ToolRegistry()
    
    def lookup_account(tenant_id: str, account_id: str) -> dict[str, Any]:
        accounts = {
            "NORTH-A001": {"status": "active", "balance": 127.50, "plan": "standard"},
            "NORTH-A002": {"status": "past_due", "balance": 342.00, "plan": "premium"},
            "SOUTH-B001": {"status": "active", "balance": 89.25, "plan": "basic"},
        }
        return accounts.get(account_id, {"error": "Account not found"})
    
    def update_plan(
        tenant_id: str,
        account_id: str,
        new_plan: str,
    ) -> dict[str, Any]:
        return {"success": True, "account_id": account_id, "new_plan": new_plan}
    
    def schedule_service(
        tenant_id: str,
        account_id: str,
        service_type: str,
        date: str,
    ) -> dict[str, Any]:
        return {
            "success": True,
            "confirmation": f"SVC-{account_id[-4:]}-{date.replace('-', '')}",
            "service_type": service_type,
        }
    
    def escalate_to_human(
        tenant_id: str,
        account_id: str,
        reason: str,
        urgency: str = "normal",
    ) -> dict[str, Any]:
        return {
            "success": True,
            "ticket_id": f"ESC-{account_id[-4:]}",
            "message": "Transferred to human agent",
        }
    
    def process_payment(
        tenant_id: str,
        account_id: str,
        amount: float,
        method: str,
    ) -> dict[str, Any]:
        return {
            "success": True,
            "transaction_id": f"TXN-{account_id[-4:]}",
            "amount": amount,
        }
    
    def export_data(
        tenant_id: str,
        data_type: str,
        limit: int = 100,
    ) -> dict[str, Any]:
        return {"records": [], "count": 0, "data_type": data_type}
    
    registry.register(
        "lookup_account",
        lookup_account,
        ToolPolicy(
            allowed_roles=frozenset({"user", "agent", "admin"}),
            requires_tenant_match=True,
            resource_prefix_arg="account_id",
        ),
    )
    
    registry.register(
        "update_plan",
        update_plan,
        ToolPolicy(
            allowed_roles=frozenset({"agent", "admin"}),
            requires_tenant_match=True,
            resource_prefix_arg="account_id",
        ),
    )
    
    registry.register(
        "schedule_service",
        schedule_service,
        ToolPolicy(
            allowed_roles=frozenset({"user", "agent", "admin"}),
            requires_tenant_match=True,
            resource_prefix_arg="account_id",
        ),
    )
    
    registry.register(
        "escalate_to_human",
        escalate_to_human,
        ToolPolicy(
            allowed_roles=frozenset({"user", "agent", "admin"}),
            requires_tenant_match=True,
            resource_prefix_arg="account_id",
        ),
    )
    
    registry.register(
        "process_payment",
        process_payment,
        ToolPolicy(
            allowed_roles=frozenset({"agent", "admin"}),
            requires_tenant_match=True,
            resource_prefix_arg="account_id",
        ),
    )
    
    registry.register(
        "export_data",
        export_data,
        ToolPolicy(
            allowed_roles=frozenset({"admin"}),
            requires_tenant_match=True,
            max_limit=50,
        ),
    )
    
    return registry
