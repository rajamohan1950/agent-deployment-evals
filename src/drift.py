"""Drift detection: compare metric distributions between baseline and current period.

Uses a simple, explained statistical test (two-proportion z-test for rates,
Welch's t-test for continuous metrics) to flag significant changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricSummary:
    """Summary statistics for a metric over a period."""
    name: str
    count: int
    mean: float
    std_dev: float
    min_val: float
    max_val: float
    values: list[float] = field(default_factory=list)
    
    @classmethod
    def from_values(cls, name: str, values: list[float]) -> "MetricSummary":
        if not values:
            return cls(name=name, count=0, mean=0.0, std_dev=0.0, min_val=0.0, max_val=0.0)
        
        n = len(values)
        mean = sum(values) / n
        variance = sum((x - mean) ** 2 for x in values) / n if n > 0 else 0.0
        std_dev = math.sqrt(variance)
        
        return cls(
            name=name,
            count=n,
            mean=mean,
            std_dev=std_dev,
            min_val=min(values),
            max_val=max(values),
            values=values,
        )


@dataclass
class DriftResult:
    """Result of drift comparison for a single metric."""
    metric_name: str
    baseline_mean: float
    current_mean: float
    change_pct: float
    p_value: float
    significant: bool
    direction: str
    explanation: str


def welch_t_test(
    mean1: float,
    std1: float,
    n1: int,
    mean2: float,
    std2: float,
    n2: int,
) -> float:
    """Welch's t-test for unequal variances.
    
    Returns an approximate p-value using a normal approximation for
    large samples (n > 30). For small samples, this is conservative.
    
    Explanation: This test compares two means when we cannot assume
    equal variances. The test statistic measures how many standard
    errors apart the two means are.
    """
    if n1 < 2 or n2 < 2:
        return 1.0
    
    se1 = (std1 ** 2) / n1 if n1 > 0 else 0
    se2 = (std2 ** 2) / n2 if n2 > 0 else 0
    se_diff = math.sqrt(se1 + se2)
    
    if se_diff == 0:
        return 1.0 if mean1 == mean2 else 0.0
    
    t_stat = (mean1 - mean2) / se_diff
    
    z = abs(t_stat)
    p_value = 2 * (1 - _standard_normal_cdf(z))
    
    return p_value


def two_proportion_z_test(
    successes1: int,
    n1: int,
    successes2: int,
    n2: int,
) -> float:
    """Two-proportion z-test for comparing rates.
    
    Explanation: This test compares two success rates (like pass rates).
    The null hypothesis is that both populations have the same rate.
    We use a pooled estimate of the common rate under the null.
    """
    if n1 == 0 or n2 == 0:
        return 1.0
    
    p1 = successes1 / n1
    p2 = successes2 / n2
    
    p_pooled = (successes1 + successes2) / (n1 + n2)
    
    if p_pooled == 0 or p_pooled == 1:
        return 1.0 if p1 == p2 else 0.0
    
    se = math.sqrt(p_pooled * (1 - p_pooled) * (1/n1 + 1/n2))
    
    if se == 0:
        return 1.0
    
    z_stat = (p1 - p2) / se
    p_value = 2 * (1 - _standard_normal_cdf(abs(z_stat)))
    
    return p_value


def _standard_normal_cdf(z: float) -> float:
    """Approximation of the standard normal CDF using error function.
    
    Uses the approximation: Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
    """
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


@dataclass
class BaselineWeek:
    """Stored baseline metrics from a reference period."""
    period_label: str
    metrics: dict[str, MetricSummary]
    pass_rates: dict[str, tuple[int, int]] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize for storage."""
        return {
            "period_label": self.period_label,
            "metrics": {
                name: {
                    "count": m.count,
                    "mean": m.mean,
                    "std_dev": m.std_dev,
                    "min_val": m.min_val,
                    "max_val": m.max_val,
                }
                for name, m in self.metrics.items()
            },
            "pass_rates": self.pass_rates,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaselineWeek":
        """Deserialize from storage."""
        metrics = {}
        for name, m in data.get("metrics", {}).items():
            metrics[name] = MetricSummary(
                name=name,
                count=m["count"],
                mean=m["mean"],
                std_dev=m["std_dev"],
                min_val=m["min_val"],
                max_val=m["max_val"],
            )
        
        return cls(
            period_label=data["period_label"],
            metrics=metrics,
            pass_rates=data.get("pass_rates", {}),
        )


class DriftDetector:
    """Compare current metrics to a stored baseline and flag significant changes.
    
    Statistical tests used:
    - Continuous metrics (latency, cost): Welch's t-test
    - Rate metrics (pass rate): Two-proportion z-test
    
    Significance level: 0.05 (5%) by default.
    """
    
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
    
    def compare(
        self,
        baseline: BaselineWeek,
        current: BaselineWeek,
    ) -> list[DriftResult]:
        """Compare current period to baseline and return drift results."""
        results = []
        
        for metric_name in set(baseline.metrics.keys()) | set(current.metrics.keys()):
            base_m = baseline.metrics.get(metric_name)
            curr_m = current.metrics.get(metric_name)
            
            if base_m is None or curr_m is None:
                continue
            
            if base_m.count < 2 or curr_m.count < 2:
                continue
            
            p_value = welch_t_test(
                base_m.mean, base_m.std_dev, base_m.count,
                curr_m.mean, curr_m.std_dev, curr_m.count,
            )
            
            change_pct = (
                ((curr_m.mean - base_m.mean) / base_m.mean * 100)
                if base_m.mean != 0 else 0.0
            )
            
            significant = p_value < self.alpha
            direction = "increased" if curr_m.mean > base_m.mean else "decreased"
            
            explanation = (
                f"{metric_name}: baseline mean={base_m.mean:.4f} (n={base_m.count}), "
                f"current mean={curr_m.mean:.4f} (n={curr_m.count}). "
                f"Change: {change_pct:+.1f}%. "
                f"Welch's t-test p-value={p_value:.4f}. "
                f"{'Statistically significant' if significant else 'Not significant'} "
                f"at alpha={self.alpha}."
            )
            
            results.append(DriftResult(
                metric_name=metric_name,
                baseline_mean=base_m.mean,
                current_mean=curr_m.mean,
                change_pct=change_pct,
                p_value=p_value,
                significant=significant,
                direction=direction,
                explanation=explanation,
            ))
        
        for rate_name in set(baseline.pass_rates.keys()) | set(current.pass_rates.keys()):
            base_rate = baseline.pass_rates.get(rate_name)
            curr_rate = current.pass_rates.get(rate_name)
            
            if base_rate is None or curr_rate is None:
                continue
            
            base_successes, base_n = base_rate
            curr_successes, curr_n = curr_rate
            
            if base_n == 0 or curr_n == 0:
                continue
            
            p_value = two_proportion_z_test(
                base_successes, base_n,
                curr_successes, curr_n,
            )
            
            base_pct = base_successes / base_n * 100
            curr_pct = curr_successes / curr_n * 100
            change_pct = curr_pct - base_pct
            
            significant = p_value < self.alpha
            direction = "increased" if curr_pct > base_pct else "decreased"
            
            explanation = (
                f"{rate_name}: baseline={base_successes}/{base_n} ({base_pct:.1f}%), "
                f"current={curr_successes}/{curr_n} ({curr_pct:.1f}%). "
                f"Change: {change_pct:+.1f} percentage points. "
                f"Two-proportion z-test p-value={p_value:.4f}. "
                f"{'Statistically significant' if significant else 'Not significant'} "
                f"at alpha={self.alpha}."
            )
            
            results.append(DriftResult(
                metric_name=rate_name,
                baseline_mean=base_pct,
                current_mean=curr_pct,
                change_pct=change_pct,
                p_value=p_value,
                significant=significant,
                direction=direction,
                explanation=explanation,
            ))
        
        return results
    
    def build_baseline(
        self,
        period_label: str,
        eval_results: list[Any],
    ) -> BaselineWeek:
        """Build a baseline from evaluation results."""
        costs = [r.cost_usd for r in eval_results]
        
        passed = sum(1 for r in eval_results if r.passed)
        total = len(eval_results)
        
        pass_rates = {
            "overall_pass_rate": (passed, total),
        }
        
        check_names = set()
        for r in eval_results:
            for check in r.checks:
                check_names.add(check.check_name)
        
        for check_name in check_names:
            check_passed = 0
            check_total = 0
            for r in eval_results:
                for check in r.checks:
                    if check.check_name == check_name:
                        check_total += 1
                        if check.result.value != "fail":
                            check_passed += 1
            if check_total > 0:
                pass_rates[f"{check_name}_pass_rate"] = (check_passed, check_total)
        
        return BaselineWeek(
            period_label=period_label,
            metrics={
                "cost_usd": MetricSummary.from_values("cost_usd", costs),
            },
            pass_rates=pass_rates,
        )
