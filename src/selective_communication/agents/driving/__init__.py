"""Driving policies and planners."""

from .heuristic_policy import HeuristicDrivingPolicy
from .planner import (
    CommunicationOraclePlanner,
    CyclicDrivingPlanner,
    HeuristicDrivingPlanner,
    MessageAwareSafetyPlanner,
    PerfectInformationSafetyPlanner,
)
from .random_planner import RandomDrivingPlanner

__all__ = [
    "HeuristicDrivingPlanner",
    "CyclicDrivingPlanner",
    "HeuristicDrivingPolicy",
    "MPCConfig",
    "ModelBasedDrivingPlanner",
    "RandomShootingMPC",
    "MessageAwareSafetyPlanner",
    "CommunicationOraclePlanner",
    "PerfectInformationSafetyPlanner",
    "RandomDrivingPlanner",
]


def __getattr__(name: str):
    """Load optional PyTorch planners only when requested."""

    if name in {
        "MPCConfig",
        "ModelBasedDrivingPlanner",
        "RandomShootingMPC",
    }:
        from .mpc import (
            ModelBasedDrivingPlanner,
            MPCConfig,
            RandomShootingMPC,
        )

        values = {
            "MPCConfig": MPCConfig,
            "ModelBasedDrivingPlanner": ModelBasedDrivingPlanner,
            "RandomShootingMPC": RandomShootingMPC,
        }

        return values[name]

    raise AttributeError(name)
