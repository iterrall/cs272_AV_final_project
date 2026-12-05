"""Tests for the reproducible random-driving baseline."""

import numpy as np

from selective_communication.agents.driving import (
    RandomDrivingPlanner,
)
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.messages import Message


def test_random_driving_is_seeded_and_returns_project_actions() -> None:
    observation = np.zeros(8, dtype=np.float32)

    first = RandomDrivingPlanner(seed=17)
    second = RandomDrivingPlanner(seed=17)

    first_actions = [
        first.plan(observation, Message.unknown())
        for _ in range(12)
    ]
    second_actions = [
        second.plan(observation, Message.unknown())
        for _ in range(12)
    ]

    assert first_actions == second_actions
    assert all(
        isinstance(action, DrivingAction)
        for action in first_actions
    )