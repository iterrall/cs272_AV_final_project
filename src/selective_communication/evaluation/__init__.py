"""Small, reproducible evaluation utilities."""

from .baselines import (
    BaselineEvaluation,
    evaluate_baseline,
    evaluate_required_baselines,
    required_baseline_factories,
)
from .oracle_experiment import OracleComparison, run_oracle_experiment

__all__ = [
    "BaselineEvaluation",
    "OracleComparison",
    "evaluate_baseline",
    "evaluate_required_baselines",
    "required_baseline_factories",
    "run_oracle_experiment",
]
