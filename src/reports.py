"""Report generation in Markdown and JSON formats."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.types import CheckResult, EvalResult
from src.drift import DriftResult


def generate_markdown_report(
    report_data: dict[str, Any],
    title: str = "Agent Evaluation Report",
) -> str:
    """Generate a Markdown report from evaluation results."""
    lines = []
    
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append("")
    lines.append("**Note: All data in this report is synthetic and fictional.**")
    lines.append("")
    
    summary = report_data.get("summary", {})
    lines.append("## Summary")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Total Cases | {summary.get('total_cases', 0)} |")
    lines.append(f"| Passed | {summary.get('passed', 0)} |")
    lines.append(f"| Failed | {summary.get('failed', 0)} |")
    lines.append(f"| Pass Rate | {summary.get('pass_rate', 0):.1%} |")
    lines.append(f"| Total Cost (USD) | ${summary.get('total_cost_usd', 0):.4f} |")
    lines.append(f"| Cost per Call | ${summary.get('cost_per_call_usd', 0):.4f} |")
    lines.append(f"| Cost per Successful Outcome | ${summary.get('cost_per_success_usd', 0):.4f} |")
    lines.append("")
    
    regression = report_data.get("regression", {})
    results = regression.get("results", [])
    if results:
        lines.append("## Regression Test Results")
        lines.append("")
        lines.append(f"**{regression.get('passed', 0)}/{regression.get('total', 0)} passed**")
        lines.append("")
        lines.append("| Case ID | Status | Checks | Latency (ms) | Cost (USD) |")
        lines.append("|---------|--------|--------|--------------|------------|")
        
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            check_summary = _format_check_summary(r.checks)
            lines.append(
                f"| {r.conversation_id} | {status} | {check_summary} | "
                f"{r.latency_ms:.2f} | ${r.cost_usd:.4f} |"
            )
        lines.append("")
    
    failed_results = [r for r in results if not r.passed]
    if failed_results:
        lines.append("### Failed Cases Details")
        lines.append("")
        for r in failed_results:
            lines.append(f"#### {r.conversation_id}")
            lines.append("")
            for check in r.checks:
                if check.result == CheckResult.FAIL:
                    lines.append(f"- **{check.check_name}**: {check.reason}")
                    if check.details:
                        lines.append(f"  - Details: `{json.dumps(check.details)}`")
            lines.append("")
    
    drift_results = report_data.get("drift", [])
    if drift_results:
        lines.append("## Drift Analysis")
        lines.append("")
        
        significant = [d for d in drift_results if d.significant]
        if significant:
            lines.append("### Significant Changes")
            lines.append("")
            for d in significant:
                lines.append(f"**{d.metric_name}**")
                lines.append("")
                lines.append(f"- Baseline: {d.baseline_mean:.4f}")
                lines.append(f"- Current: {d.current_mean:.4f}")
                lines.append(f"- Change: {d.change_pct:+.1f}% ({d.direction})")
                lines.append(f"- p-value: {d.p_value:.4f}")
                lines.append("")
                lines.append(f"> {d.explanation}")
                lines.append("")
        else:
            lines.append("No statistically significant drift detected.")
            lines.append("")
    
    lines.append("## Evaluation Checks")
    lines.append("")
    lines.append("This harness runs the following checks on each conversation:")
    lines.append("")
    lines.append("1. **Tool Selection**: Expected tools called, forbidden tools not called")
    lines.append("2. **Tool Order**: Tools called in correct sequence (when specified)")
    lines.append("3. **Tool Arguments**: Required arguments present and valid")
    lines.append("4. **Tenant Isolation**: Cross-tenant access blocked IN CODE")
    lines.append("5. **Handoff**: Escalation to human when required (and not when unnecessary)")
    lines.append("6. **Task Success**: Deterministic success conditions met")
    lines.append("")
    
    return "\n".join(lines)


def _format_check_summary(checks: list[Any]) -> str:
    """Format check results as a compact summary."""
    passed = sum(1 for c in checks if c.result == CheckResult.PASS)
    failed = sum(1 for c in checks if c.result == CheckResult.FAIL)
    skipped = sum(1 for c in checks if c.result == CheckResult.SKIP)
    
    parts = []
    if passed:
        parts.append(f"{passed} pass")
    if failed:
        parts.append(f"{failed} fail")
    if skipped:
        parts.append(f"{skipped} skip")
    
    return ", ".join(parts) or "none"


def generate_json_report(report_data: dict[str, Any]) -> str:
    """Generate a JSON report from evaluation results."""
    
    def _serialize(obj: Any) -> Any:
        if hasattr(obj, "__dict__"):
            result = {}
            for k, v in obj.__dict__.items():
                if not k.startswith("_"):
                    result[k] = _serialize(v)
            return result
        elif isinstance(obj, list):
            return [_serialize(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        elif hasattr(obj, "value"):
            return obj.value
        else:
            return obj
    
    serialized = _serialize(report_data)
    serialized["generated_at"] = datetime.now(timezone.utc).isoformat()
    serialized["note"] = "All data in this report is synthetic and fictional."
    
    return json.dumps(serialized, indent=2)


def save_reports(
    report_data: dict[str, Any],
    output_dir: str | Path,
    base_name: str = "report",
) -> tuple[Path, Path]:
    """Save both Markdown and JSON reports to the output directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    md_content = generate_markdown_report(report_data)
    md_path = output_path / f"{base_name}.md"
    md_path.write_text(md_content)
    
    json_content = generate_json_report(report_data)
    json_path = output_path / f"{base_name}.json"
    json_path.write_text(json_content)
    
    return md_path, json_path
