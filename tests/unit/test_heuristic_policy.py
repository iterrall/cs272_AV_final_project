"""Unit tests for the pre-communication heuristic driving policy."""

import numpy as np

from selective_communication.agents.driving.heuristic_policy import HeuristicDrivingPolicy
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.observations import LocalObservation


def _observation(**overrides: float | int) -> LocalObservation:
    values: dict[str, float | int] = {
        "ego_speed": 20.0,
        "ego_lane_index": 0,
        "target_lane_index": 1,
        "target_front_distance": 30.0,
        "target_front_relative_speed": 0.0,
        "target_rear_distance": 30.0,
        "target_rear_relative_speed": 0.0,
        "background_vehicle_count": 0,
    }
    values.update(overrides)
    return LocalObservation(**values)


def test_heuristic_changes_lanes_when_the_visible_gap_is_safe() -> None:
    policy = HeuristicDrivingPolicy(safe_gap_threshold=8.0)

    assert policy.select_action(_observation()) is DrivingAction.CHANGE_LANE


def test_heuristic_decelerates_when_a_visible_vehicle_is_risky() -> None:
    policy = HeuristicDrivingPolicy(safe_gap_threshold=8.0)

    assert (
        policy.select_action(
            _observation(target_front_distance=5.0, target_front_relative_speed=-2.0)
        )
        is DrivingAction.DECELERATE
    )


def test_heuristic_keeps_speed_after_reaching_target_lane() -> None:
    policy = HeuristicDrivingPolicy()

    assert policy.select_action(_observation(ego_lane_index=1)) is DrivingAction.KEEP_SPEED


def test_heuristic_accepts_the_same_vector_given_to_a_learned_policy() -> None:
    policy = HeuristicDrivingPolicy()
    vector = _observation().to_array()

    assert policy(vector) == int(DrivingAction.CHANGE_LANE)
    assert isinstance(vector, np.ndarray)
