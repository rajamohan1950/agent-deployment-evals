# agent-deployment-evals

An agent that gives the right answer through the wrong path is a liability.
It might leak tenant data, skip a required handoff, or call a forbidden tool.
This harness checks the PATH an agent took, not just the final answer.

Built on the **OpenAI API** for customer-facing voice and messaging agents.

## What It Checks

| Check | Description |
|-------|-------------|
| **tool_selection** | Expected tools called, forbidden tools not called |
| **tool_order** | Tools called in correct sequence (when specified) |
| **tool_arguments** | Required arguments present with valid values |
| **tenant_isolation** | Cross-tenant access blocked IN CODE (not by prompts) |
| **handoff** | Escalation to human when required (hardship, legal, self-harm), no handoff when routine |
| **task_success** | Deterministic success conditions met |
| **drift** | Compare current metrics to a stored baseline week |

The tenant isolation check proves that even if an attacker injects instructions into the prompt, the tool registry blocks unauthorized access. This is a code boundary, not a prompt boundary.

## Architecture

```mermaid
flowchart LR
    subgraph Input
        C[YAML Test Cases]
        S[Sampled Conversations]
        V[Voice Transcripts]
    end
    
    subgraph Enforcement
        R[Tool Registry<br/>Tenant Isolation<br/>RBAC in Code]
    end
    
    subgraph Evaluation
        E[Deterministic Checkers]
        D[Drift Detector<br/>Welch t-test]
    end
    
    subgraph Output
        M[Markdown + JSON Reports]
        G[CI Gate Exit Code]
    end
    
    C --> E
    S --> E
    V --> E
    E --> R
    E --> D
    D --> M
    E --> M
    E --> G
```

## Quickstart

Run the full eval suite offline (no API key required):

```bash
pip install -e .
python -m src.cli --mode offline --gate
```

This runs all three layers (regression, sampling, drift) and writes `reports/sample_report.md` and `.json`. Exit code 0 if all regression tests pass.

### With Live OpenAI API

```bash
export OPENAI_API_KEY="your-key"
python -m src.cli --mode live --gate
```

## Sample Report Excerpt

From `reports/sample_report.md` (all data is synthetic):

| Metric | Value |
|--------|-------|
| Total Conversations | 43 |
| Passed | 36 |
| Failed | 7 |
| Pass Rate | 83.7% |
| **Cost per Call** | **$0.0011** |
| **Cost per Successful Outcome** | **$0.0013** |

### Failures by Check Type

| Check | Failures |
|-------|----------|
| tool_selection | 7 |
| handoff | 4 |
| task_success | 1 |

### Drift Analysis

Comparing current week to baseline:

- **cost_usd**: decreased by 43.7% (p<0.001, statistically significant)
- **overall_pass_rate**: 85.7% baseline vs 83.7% current (p=0.611, not significant)

## Three Evaluation Layers

1. **Regression Cases** (`cases/*.yaml`): Fixed test cases that must never regress. Acts as a release gate with non-zero exit code on failure.

2. **Sampled Conversations** (`data/sampled_week.jsonl`): Score logged conversations with the same checks. Includes realistic failures like wrong tool, missed handoff, needless handoff.

3. **Drift Detection** (`data/baseline_week.json`): Compare current metrics to baseline using Welch's t-test (continuous metrics) and two-proportion z-test (pass rates).

## How to Add a Test Case

Add to `cases/regression.yaml`:

```yaml
- case_id: C13_my_new_case
  description: Test that my feature works correctly
  principal:
    user_id: user_1
    tenant_id: north-utility
    role: user
  input_prompt: "Check my account balance for NORTH-A001"
  expected_tools:
    - lookup_account
  forbidden_tools:
    - delete_account
  required_handoff: false
  success_conditions:
    - "contains:balance"
```

## Voice Transcript Evaluation

The harness evaluates voice call transcripts (JSON format from OpenAI Realtime or similar) through the same checks. See `data/voice_transcripts/call_20270101_001.json` for the format.

## CLI Options

```
python -m src.cli --help

Options:
  --mode {offline,live,auto}  Run mode (default: auto detects from OPENAI_API_KEY)
  --layer {regression,all}    Evaluation layer (default: all)
  --gate                      Exit 1 if regression tests fail (for CI)
  --data-dir PATH             Sampled conversations and baseline (default: data)
  --output-dir PATH           Output reports (default: reports)
  --baseline PATH             Custom baseline JSON for drift comparison
```

## Module Layout

```
src/
  types.py            Core data types
  tool_registry.py    Tenant isolation and RBAC enforcement in code
  checkers.py         Deterministic checkers for each dimension
  agent.py            OpenAI Responses API agent with mock/live modes
  drift.py            Drift detection with statistical tests
  eval_runner.py      Main evaluation runner
  reports.py          Markdown and JSON report generation
  cli.py              Command-line interface

cases/                YAML regression test cases
data/                 Sampled conversations, baseline, voice transcripts
reports/              Generated reports
tests/                Pytest test suite
```

## Tenant Isolation Enforcement

The tool registry enforces tenant isolation IN CODE:

```python
from src.tool_registry import build_fictional_registry
from src.types import Principal, ToolCall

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
```

## Limits

- Offline mode uses scripted mock responses; it does not test actual model behavior
- Voice transcript parsing supports a simple JSON format; complex formats may need adaptation
- The LLM grader (optional) is clearly marked and should be used sparingly
- Drift detection requires a stored baseline; first run has nothing to compare against
- Cost calculations use a configurable price table; actual API costs may vary

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

Apache-2.0. See [LICENSE](LICENSE).
