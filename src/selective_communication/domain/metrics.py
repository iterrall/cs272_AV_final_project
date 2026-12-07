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
    deadline_failure_penalty: float = 0.0
    unsafe_lane_change_penalty: float = 0.0

    @property
    def driving_reward(self) -> float:
        """Reward before communication cost."""

        return float(
            self.progress_reward
            + self.lane_change_success_reward
            - self.collision_penalty
            - self.ttc_violation_penalty
            - self.gap_violation_penalty
            - self.deadline_failure_penalty
            - self.unsafe_lane_change_penalty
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
    requested_slots: int = 0
    full_communication: bool = False
    deadline_failure: bool = False
    merge_success: bool = False
    unsafe_lane_change: bool = False
    lane_change_attempted: bool = False
    lane_change_completed: bool = False
    safe_lane_change_event: bool | None = None
    unsafe_lane_change_event: bool | None = None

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
            "requested_slots": self.requested_slots,
            "full_communication": self.full_communication,
            "deadline_failure": self.deadline_failure,
            "merge_success": self.merge_success,
            "unsafe_lane_change": self.unsafe_lane_change,
            "lane_change_attempted": self.lane_change_attempted,
            "lane_change_completed": self.lane_change_completed,
            "safe_lane_change_event": self.safe_lane_change_event,
            "unsafe_lane_change_event": self.unsafe_lane_change_event,
        }


@dataclass(slots=True)
class EpisodeMetrics:
    """Aggregated metrics for one episode.

    ``safe_lane_change_count`` counts safe lane-change completion events in
    every scenario type. ``merge_success_count`` is narrower: it counts only
    the explicit time-critical merge event, which requires completion inside
    the configured merge window. Consequently, an ordinary closing-gap
    episode may have one safe lane change and ``task_success=True`` while
    retaining ``merge_success_count == 0``.
    """

    steps: int = 0
    collision_count: int = 0
    safe_lane_change_count: int = 0
    ttc_violation_count: int = 0
    gap_violation_count: int = 0
    deadline_failure_count: int = 0
    unsafe_lane_change_count: int = 0
    merge_success_count: int = 0
    lane_change_attempt_count: int = 0
    lane_change_completed_count: int = 0
    task_success: bool = False
    request_count: int = 0
    full_communication_count: int = 0
    transmitted_bits: int = 0
    driving_reward: float = 0.0
    communication_cost: float = 0.0
    net_reward: float = 0.0

    def add(self, metrics: StepMetrics) -> None:
        """Add one step without mixing safety metrics into reward fields."""

        self.steps += 1
        self.collision_count += int(metrics.collision)
        safe_event = (
            metrics.safe_lane_change
            if metrics.safe_lane_change_event is None
            else metrics.safe_lane_change_event
        )
        unsafe_event = (
            metrics.unsafe_lane_change
            if metrics.unsafe_lane_change_event is None
            else metrics.unsafe_lane_change_event
        )
        self.safe_lane_change_count += int(safe_event and not unsafe_event)
        self.ttc_violation_count += int(metrics.ttc_violation)
        self.gap_violation_count += int(metrics.gap_violation)
        # Collision and deadline failure are mutually exclusive terminal
        # outcomes. Keep episode accounting stable if a legacy environment
        # reports both flags on one step.
        deadline_failure = metrics.deadline_failure and not metrics.collision
        self.deadline_failure_count += int(deadline_failure)
        self.unsafe_lane_change_count += int(unsafe_event)
        self.merge_success_count += int(metrics.merge_success)
        self.lane_change_attempt_count += int(metrics.lane_change_attempted)
        self.lane_change_completed_count += int(metrics.lane_change_completed)

        # task success is an episode-level outcome. a later collision invalidates
        # an earlier completion, and a lane change without task completion is
        # not sufficient for time-critical merge success.
        self.task_success = (
            (self.task_success or metrics.task_success)
            and self.collision_count == 0
            and self.deadline_failure_count == 0
        )
        requested_slots = metrics.requested_slots
        if requested_slots == 0 and metrics.request_action is not RequestAction.NO_REQUEST:
            # backward-compatible fallback for manually constructed metrics.
            requested_slots = 1
        self.request_count += requested_slots
        self.full_communication_count += int(metrics.full_communication)
        self.transmitted_bits += metrics.transmitted_bits
        self.driving_reward += metrics.driving_reward
        self.communication_cost += metrics.communication_cost
        self.net_reward += metrics.net_reward

    def merge(self, other: EpisodeMetrics) -> None:
        """Merge another episode aggregate without averaging away counts."""

        self.steps += other.steps
        self.collision_count += other.collision_count
        self.safe_lane_change_count += other.safe_lane_change_count
        self.ttc_violation_count += other.ttc_violation_count
        self.gap_violation_count += other.gap_violation_count
        self.deadline_failure_count += other.deadline_failure_count
        self.unsafe_lane_change_count += other.unsafe_lane_change_count
        self.merge_success_count += other.merge_success_count
        self.lane_change_attempt_count += other.lane_change_attempt_count
        self.lane_change_completed_count += other.lane_change_completed_count
        self.task_success = (
            (self.task_success or other.task_success)
            and self.collision_count == 0
            and self.deadline_failure_count == 0
        )
        self.request_count += other.request_count
        self.full_communication_count += other.full_communication_count
        self.transmitted_bits += other.transmitted_bits
        self.driving_reward += other.driving_reward
        self.communication_cost += other.communication_cost
        self.net_reward += other.net_reward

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
            "deadline_failure_count": self.deadline_failure_count,
            "unsafe_lane_change_count": self.unsafe_lane_change_count,
            "merge_success_count": self.merge_success_count,
            "lane_change_attempt_count": self.lane_change_attempt_count,
            "lane_change_completed_count": self.lane_change_completed_count,
            "task_success": self.task_success,
            "request_count": self.request_count,
            "full_communication_count": self.full_communication_count,
            "request_rate": self.request_rate,
            "transmitted_bits": self.transmitted_bits,
            "driving_reward": self.driving_reward,
            "communication_cost": self.communication_cost,
            "net_reward": self.net_reward,
            "collision_rate": self.collision_rate,
        }
