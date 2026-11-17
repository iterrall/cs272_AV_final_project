"""Driving policies used before learned planning is added."""

from .heuristic_policy import HeuristicDrivingPolicy
from .planner import (
    CyclicDrivingPlanner,
    HeuristicDrivingPlanner,
    MessageAwareSafetyPlanner,
    OracleSafetyPlanner,
)

__all__ = [
    "HeuristicDrivingPlanner",
    "CyclicDrivingPlanner",
    "HeuristicDrivingPolicy",
    "MPCConfig",
    "ModelBasedDrivingPlanner",
    "RandomShootingMPC",
    "MessageAwareSafetyPlanner",
    "OracleSafetyPlanner",
]


def __getattr__(name: str):
    """Load optional PyTorch MPC symbols only when explicitly requested."""

    if name in {"MPCConfig", "ModelBasedDrivingPlanner", "RandomShootingMPC"}:
        from .mpc import ModelBasedDrivingPlanner, MPCConfig, RandomShootingMPC

        return {
            "MPCConfig": MPCConfig,
            "ModelBasedDrivingPlanner": ModelBasedDrivingPlanner,
            "RandomShootingMPC": RandomShootingMPC,
        }[name]
    raise AttributeError(name)
