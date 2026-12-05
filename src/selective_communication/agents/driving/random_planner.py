"""Seeded random driving baseline."""

from __future__ import annotations

import numpy as np

from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.messages import Message


class RandomDrivingPlanner:
    """Choose reproducible random driving actions."""

    name = "random_driving"

    def __init__(self, *, seed: int = 0) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.actions: list[DrivingAction] = []

    def plan(
        self,
        observation: np.ndarray,
        message: Message,
    ) -> DrivingAction:
        del observation, message

        action = DrivingAction(
            int(self.rng.integers(len(DrivingAction)))
        )
        self.actions.append(action)
        return action
