"""Unit tests for driving-only safety outcomes."""

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.states import VehicleState
from selective_communication.environment.safety_checker import SafetyChecker


def _vehicle(
    vehicle_id: str,
    *,
    lane_index: int,
    position: float,
    speed: float,
    is_ego: bool = False,
) -> VehicleState:
    return VehicleState(
        vehicle_id=vehicle_id,
        lane_index=lane_index,
        longitudinal_position=position,
        speed=speed,
        is_ego=is_ego,
    )


def test_safe_lane_change_requires_a_large_gap_and_no_collision() -> None:
    checker = SafetyChecker(EnvironmentConfig())
    ego = _vehicle("ego", lane_index=1, position=100.0, speed=20.0, is_ego=True)
    front = _vehicle("front", lane_index=1, position=130.0, speed=20.0)
    rear = _vehicle("rear", lane_index=1, position=70.0, speed=20.0)

    status = checker.evaluate_states(
        ego,
        (front, rear),
        target_lane_index=1,
        lane_change_attempted=True,
    )

    assert status.minimum_gap == 25.0
    assert not status.gap_violation
    assert not status.ttc_violation
    assert status.lane_change_completed
    assert status.safe_lane_change


def test_unsafe_lane_change_reports_gap_ttc_and_collision_failures() -> None:
    checker = SafetyChecker(EnvironmentConfig())
    ego = _vehicle("ego", lane_index=1, position=100.0, speed=20.0, is_ego=True)
    rear = _vehicle("rear", lane_index=1, position=94.0, speed=25.0)

    status = checker.evaluate_states(
        ego,
        (rear,),
        target_lane_index=1,
        lane_change_attempted=True,
        collision=True,
    )

    assert status.collision
    assert status.minimum_gap == 1.0
    assert status.minimum_ttc == 0.2
    assert status.gap_violation
    assert status.ttc_violation
    assert not status.safe_lane_change
