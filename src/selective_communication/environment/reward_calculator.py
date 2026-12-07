"""Separate driving reward, safety penalties, and communication cost."""

from __future__ import annotations

from typing import Any

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.metrics import RewardBreakdown


class RewardCalculator:
    """Calculate transparent reward components from public step metrics."""

    def __init__(self, config: EnvironmentConfig) -> None:
        self.config = config

    def calculate(
        self,
        *,
        progress_reward: float,
        info: dict[str, Any],
        communication_cost: float,
    ) -> RewardBreakdown:
        """Return reward components and subtract the request cost exactly once."""

        if communication_cost < 0:
            raise ValueError("communication_cost must be non-negative")
        time_critical_merge = "deadline_failure" in info or "merge_success" in info
        merge_success = bool(info.get("merge_success", False))
        safe_lane_change = bool(info.get("safe_lane_change", False))
        collision = bool(info.get("collision", False))
        # Collision is the terminal safety outcome. Do not additionally charge
        # a deadline penalty if a legacy or malformed caller reports both.
        deadline_failure = bool(info.get("deadline_failure", False)) and not collision
        return RewardBreakdown(
            progress_reward=float(progress_reward) * self.config.progress_reward_scale,
            lane_change_success_reward=(
                (
                    self.config.successful_merge_reward
                    if merge_success
                    else 0.0
                )
                if time_critical_merge
                else self.config.lane_change_success_reward
                if safe_lane_change
                else 0.0
            ),
            collision_penalty=(
                self.config.collision_penalty if collision else 0.0
            ),
            ttc_violation_penalty=(
                self.config.ttc_violation_penalty if bool(info.get("ttc_violation", False)) else 0.0
            ),
            gap_violation_penalty=(
                self.config.gap_violation_penalty if bool(info.get("gap_violation", False)) else 0.0
            ),
            communication_cost=float(communication_cost),
            deadline_failure_penalty=(
                self.config.deadline_failure_penalty
                if deadline_failure
                else 0.0
            ),
            unsafe_lane_change_penalty=(
                self.config.unsafe_lane_change_penalty
                if bool(info.get("unsafe_lane_change_event", False))
                else 0.0
            ),
        )
