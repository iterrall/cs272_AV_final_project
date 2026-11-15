"""A deterministic driving-only heuristic for Lab 2-style rollouts."""

from __future__ import annotations

from typing import Any

import numpy as np

from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.observations import LocalObservation


class HeuristicDrivingPolicy:
    """Choose a lane change only when the visible target lane looks safe.

    This policy deliberately receives only the public local observation. It never
    reads the environment's debug info or hidden scenario layout.
    """

    def __init__(
        self,
        *,
        safe_gap_threshold: float = 8.0,
        target_lane_index: int | None = None,
    ) -> None:
        if safe_gap_threshold <= 0:
            raise ValueError("safe_gap_threshold must be positive")
        self.safe_gap_threshold = safe_gap_threshold
        self.target_lane_index = target_lane_index

    def select_action(self, observation: LocalObservation | np.ndarray) -> DrivingAction:
        """Select a project driving action from public observation data."""

        if isinstance(observation, np.ndarray):
            observation = LocalObservation.from_array(observation)
        target_lane = (
            self.target_lane_index
            if self.target_lane_index is not None
            else observation.target_lane_index
        )
        if observation.ego_lane_index == target_lane:
            return DrivingAction.KEEP_SPEED

        front_risk = (
            observation.target_front_distance < self.safe_gap_threshold
            and observation.target_front_relative_speed < 0
        )
        rear_risk = (
            observation.target_rear_distance < self.safe_gap_threshold
            and observation.target_rear_relative_speed > 0
        )
        if front_risk or rear_risk:
            return DrivingAction.DECELERATE
        return DrivingAction.CHANGE_LANE

    def __call__(
        self,
        observation: np.ndarray,
        info: dict[str, Any] | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Provide the same callable shape used by seeded rollout collection."""

        del info, rng
        return int(self.select_action(observation))
