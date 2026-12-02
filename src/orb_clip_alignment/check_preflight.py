#!/usr/bin/env python3
"""Enforce the 10k alignment preflight acceptance gates."""

import argparse
import json
import math
from pathlib import Path


def binomial_upper_tail(n: int, hits: int, probability: float) -> float:
    """Return P[X >= hits] for X ~ Binomial(n, probability)."""
    if n < 1 or not 0.0 < probability < 1.0:
        raise ValueError("n must be positive and probability must be in (0, 1)")
    if hits <= 0:
        return 1.0
    if hits > n:
        return 0.0
    term = (1.0 - probability) ** n
    lower_terms = [term]
    for k in range(1, hits):
        term *= (n - k + 1) / k * probability / (1.0 - probability)
        lower_terms.append(term)
    return max(0.0, min(1.0, 1.0 - math.fsum(lower_terms)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--recall-significance-alpha", type=float, default=0.05)
    parser.add_argument("--min-effective-rank", type=float, default=8.0)
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text())
    initial = report["initial_validation"]
    n = int(report["examples"])
    recall_hits = int(round(float(report["recall_at_1"]) * n))
    recall_random_p_value = binomial_upper_tail(n, recall_hits, 1.0 / n)
    failures = []
    if report["validation_text_to_orb_loss"] >= initial["validation_text_to_orb_loss"]:
        failures.append("validation CLIP loss did not decrease")
    if recall_random_p_value >= args.recall_significance_alpha:
        failures.append(
            "Recall@1 is not significantly above the random 1/N baseline "
            f"(hits={recall_hits}/{n}, one-sided binomial p={recall_random_p_value:.6g})"
        )
    if report["student_effective_rank"] < args.min_effective_rank:
        failures.append("student embedding effective rank indicates collapse")
    if not report.get("zero_truncation_verified"):
        failures.append("zero-truncation check was not recorded")
    result = {
        "status": "fail" if failures else "pass",
        "failures": failures,
        "recall_at_1_hits": recall_hits,
        "recall_random_p_value": recall_random_p_value,
        "recall_significance_alpha": args.recall_significance_alpha,
        "report": str(args.report),
    }
    print(json.dumps(result, sort_keys=True))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
