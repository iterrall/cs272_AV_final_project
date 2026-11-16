"""Policy and planner interfaces shared by orchestration components."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.messages import Message


class DrivingPlanner(Protocol):
    """Choose driving actions from local information and an optional message."""

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        """Return one project-owned driving action."""
