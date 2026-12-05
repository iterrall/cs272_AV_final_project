"""Agent interfaces and policies."""

from .interfaces import DrivingPlanner
from .request_policies import (
    BaseRequestPolicy,
    CommunicationDecision,
    CyclicRequestPolicy,
    FullCommunicationPolicy,
    FullCommunicationRequestPolicy,
    NoCommunicationPolicy,
    NoCommunicationRequestPolicy,
    PlanningValueRequestPolicy,
    RandomRequestPolicy,
    RequestPolicy,
    RLRequestPolicy,
)

__all__ = [
    "BaseRequestPolicy",
    "CommunicationDecision",
    "CyclicRequestPolicy",
    "DrivingPlanner",
    "FullCommunicationPolicy",
    "FullCommunicationRequestPolicy",
    "NoCommunicationPolicy",
    "NoCommunicationRequestPolicy",
    "PlanningValueRequestPolicy",
    "RLRequestPolicy",
    "RandomRequestPolicy",
    "RequestPolicy",
    "PPORequestPolicy",
    "PPORequestPolicyConfig",
    "PPORequestPolicyTrainer",
    "PPOTrainingResult",
]


def __getattr__(name: str):
    """Load optional PPO symbols lazily."""

    if name in {
        "PPORequestPolicy",
        "PPORequestPolicyConfig",
        "PPORequestPolicyTrainer",
        "PPOTrainingResult",
    }:
        from .request_policy_rl import (
            PPORequestPolicy,
            PPORequestPolicyConfig,
            PPORequestPolicyTrainer,
            PPOTrainingResult,
        )

        values = {
            "PPORequestPolicy": PPORequestPolicy,
            "PPORequestPolicyConfig": PPORequestPolicyConfig,
            "PPORequestPolicyTrainer": PPORequestPolicyTrainer,
            "PPOTrainingResult": PPOTrainingResult,
        }
        return values[name]

    raise AttributeError(name)