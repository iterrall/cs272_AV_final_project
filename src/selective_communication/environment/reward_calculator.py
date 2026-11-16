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
        return RewardBreakdown(
            progress_reward=float(progress_reward),
            lane_change_success_reward=(
                self.config.lane_change_success_reward
                if bool(info.get("safe_lane_change", False))
                else 0.0
            ),
            collision_penalty=(
                self.config.collision_penalty if bool(info.get("collision", False)) else 0.0
            ),
            ttc_violation_penalty=(
                self.config.ttc_violation_penalty if bool(info.get("ttc_violation", False)) else 0.0
            ),
            gap_violation_penalty=(
                self.config.gap_violation_penalty if bool(info.get("gap_violation", False)) else 0.0
            ),
            communication_cost=float(communication_cost),
        )
