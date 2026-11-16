"""Reward and evaluation metrics shared by environments and experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .actions import RequestAction
from .messages import Message


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """Separate reward components for one decision window."""

    progress_reward: float
    lane_change_success_reward: float
    collision_penalty: float
    ttc_violation_penalty: float
    gap_violation_penalty: float
    communication_cost: float

    @property
    def driving_reward(self) -> float:
        """Reward before communication cost."""

        return float(
            self.progress_reward
            + self.lane_change_success_reward
            - self.collision_penalty
            - self.ttc_violation_penalty
            - self.gap_violation_penalty
        )

    @property
    def net_reward(self) -> float:
        """Reward after the communication cost is applied exactly once."""

        return float(self.driving_reward - self.communication_cost)


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """Safety, task, and communication metrics for one step."""

    collision: bool
    safe_lane_change: bool
    task_success: bool
    ttc_violation: bool
    gap_violation: bool
    minimum_gap: float
    minimum_ttc: float
    request_action: RequestAction
    message: Message
    transmitted_bits: int
    driving_reward: float
    communication_cost: float
    net_reward: float

    def to_mapping(self) -> dict[str, Any]:
        """Return JSON-compatible metrics for logs and manifests."""

        return {
            "collision": self.collision,
            "safe_lane_change": self.safe_lane_change,
            "task_success": self.task_success,
            "ttc_violation": self.ttc_violation,
            "gap_violation": self.gap_violation,
            "minimum_gap": self.minimum_gap,
            "minimum_ttc": self.minimum_ttc,
            "request_action": self.request_action.name,
            "message": self.message.to_mapping(),
            "transmitted_bits": self.transmitted_bits,
            "driving_reward": self.driving_reward,
            "communication_cost": self.communication_cost,
            "net_reward": self.net_reward,
        }


@dataclass(slots=True)
class EpisodeMetrics:
    """Aggregated metrics for one episode."""

    steps: int = 0
    collision_count: int = 0
    safe_lane_change_count: int = 0
    ttc_violation_count: int = 0
    gap_violation_count: int = 0
    task_success: bool = False
    request_count: int = 0
    transmitted_bits: int = 0
    driving_reward: float = 0.0
    communication_cost: float = 0.0
    net_reward: float = 0.0

    def add(self, metrics: StepMetrics) -> None:
        """Add one step without mixing safety metrics into reward fields."""

        self.steps += 1
        self.collision_count += int(metrics.collision)
        self.safe_lane_change_count += int(metrics.safe_lane_change)
        self.ttc_violation_count += int(metrics.ttc_violation)
        self.gap_violation_count += int(metrics.gap_violation)
        self.task_success = self.task_success or metrics.task_success
        self.request_count += int(metrics.request_action is not RequestAction.NO_REQUEST)
        self.transmitted_bits += metrics.transmitted_bits
        self.driving_reward += metrics.driving_reward
        self.communication_cost += metrics.communication_cost
        self.net_reward += metrics.net_reward

    @property
    def collision_rate(self) -> float:
        return self.collision_count / self.steps if self.steps else 0.0

    @property
    def request_rate(self) -> float:
        return self.request_count / self.steps if self.steps else 0.0

    def to_mapping(self) -> dict[str, Any]:
        """Return a serializable aggregate."""

        return {
            "steps": self.steps,
            "collision_count": self.collision_count,
            "safe_lane_change_count": self.safe_lane_change_count,
            "ttc_violation_count": self.ttc_violation_count,
            "gap_violation_count": self.gap_violation_count,
            "task_success": self.task_success,
            "request_count": self.request_count,
            "request_rate": self.request_rate,
            "transmitted_bits": self.transmitted_bits,
            "driving_reward": self.driving_reward,
            "communication_cost": self.communication_cost,
            "net_reward": self.net_reward,
            "collision_rate": self.collision_rate,
        }
