"""Command-line interface for agent evaluation.

ONE COMMAND to run the full eval suite in offline mode (no API key required).
With OPENAI_API_KEY set, runs against the live API.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from src.eval_runner import EvalRunner, RunConfig, check_gate
from src.reports import save_reports, generate_markdown_report
from src.types import PriceTable


def main() -> int:
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="agent-evals",
        description="Evaluate voice and messaging agents against deterministic checks",
    )
    
    parser.add_argument(
        "--mode",
        choices=["offline", "live", "auto"],
        default="auto",
        help="Run mode: offline uses mock responses, live uses API, auto detects from OPENAI_API_KEY",
    )
    parser.add_argument(
        "--cases-dir",
        default="cases",
        help="Directory containing YAML test cases (default: cases)",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory for output reports (default: reports)",
    )
    parser.add_argument(
        "--baseline",
        help="Path to baseline JSON for drift comparison",
    )
    parser.add_argument(
        "--save-baseline",
        help="Save current results as baseline to this path",
    )
    parser.add_argument(
        "--layer",
        choices=["regression", "all"],
        default="all",
        help="Evaluation layer to run (default: all)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON report to stdout instead of Markdown",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Exit with code 1 if any test fails (for CI)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed output",
    )
    parser.add_argument(
        "--price-input",
        type=float,
        default=0.0025,
        help="Price per 1K input tokens in USD (default: 0.0025)",
    )
    parser.add_argument(
        "--price-output",
        type=float,
        default=0.01,
        help="Price per 1K output tokens in USD (default: 0.01)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing sampled conversations and baseline (default: data)",
    )
    parser.add_argument(
        "--report-name",
        default="sample_report",
        help="Base name for output report files (default: sample_report)",
    )
    
    args = parser.parse_args()
    
    mode = args.mode
    if mode == "auto":
        mode = "live" if os.environ.get("OPENAI_API_KEY") else "offline"
    
    config = RunConfig(
        mode=mode,
        cases_dir=args.cases_dir,
        data_dir=args.data_dir,
        baseline_path=args.baseline,
        price_table=PriceTable(
            input_token_price_per_1k=args.price_input,
            output_token_price_per_1k=args.price_output,
        ),
    )
    
    runner = EvalRunner(config=config)
    
    if args.verbose:
        print(f"Running in {mode} mode...")
        if mode == "offline":
            print("(Using mock responses, no API key required)")
        print()
    
    if args.layer == "regression":
        results = runner.run_regression()
        report_data = {
            "summary": {
                "total_cases": len(results),
                "passed": sum(1 for r in results if r.passed),
                "failed": sum(1 for r in results if not r.passed),
                "pass_rate": sum(1 for r in results if r.passed) / len(results) if results else 0,
                "total_cost_usd": sum(r.cost_usd for r in results),
                "cost_per_call_usd": sum(r.cost_usd for r in results) / len(results) if results else 0,
                "cost_per_success_usd": (
                    sum(r.cost_usd for r in results) / sum(1 for r in results if r.passed)
                    if any(r.passed for r in results) else 0
                ),
            },
            "regression": {
                "results": results,
                "passed": sum(1 for r in results if r.passed),
                "total": len(results),
            },
            "drift": [],
        }
    else:
        report_data = runner.run_all()
        results = report_data["regression"]["results"]
    
    if args.save_baseline:
        from src.drift import DriftDetector
        detector = DriftDetector()
        baseline = detector.build_baseline("current", results)
        baseline_path = Path(args.save_baseline)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        with open(baseline_path, "w") as f:
            json.dump(baseline.to_dict(), f, indent=2)
        if args.verbose:
            print(f"Saved baseline to {baseline_path}")
    
    if args.json:
        from src.reports import generate_json_report
        print(generate_json_report(report_data))
    else:
        output_dir = Path(args.output_dir)
        md_path, json_path = save_reports(report_data, output_dir, base_name=args.report_name)
        
        print(generate_markdown_report(report_data))
        
        if args.verbose:
            print(f"\nReports saved to:")
            print(f"  Markdown: {md_path}")
            print(f"  JSON: {json_path}")
    
    if args.gate:
        regression_results = report_data.get("regression", {}).get("results", results)
        return check_gate(regression_results)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
