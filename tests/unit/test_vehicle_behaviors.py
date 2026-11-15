"""Unit tests for deterministic neighbor behavior strategies."""

from types import SimpleNamespace

import pytest

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictType, DistanceBin, GapTrend
from selective_communication.domain.states import ScenarioActor
from selective_communication.environment.vehicle_behaviors import (
    BackgroundTrafficBehavior,
    ClosingGapBehavior,
    IncomingMergeBehavior,
)


def test_closing_gap_behavior_accelerates_toward_a_faster_target() -> None:
    behavior = ClosingGapBehavior(EnvironmentConfig(closing_gap_min_relative_speed=2.0))
    vehicle = SimpleNamespace(speed=20.0, action=None)
    ego = SimpleNamespace(speed=24.0)

    behavior.before_step(vehicle, ego, 1 / 15)

    assert vehicle.action["steering"] == 0.0
    assert vehicle.action["acceleration"] == pytest.approx(3.0)
    assert behavior.conflict_type is ConflictType.CLOSING_GAP
    assert behavior.intent_label == "accelerate"


def test_conflict_behavior_returns_a_compact_truthful_reply() -> None:
    behavior = ClosingGapBehavior(EnvironmentConfig())
    vehicle = SimpleNamespace(position=[90.0, 0.0], speed=24.0, action=None)
    ego = SimpleNamespace(position=[100.0, 0.0], speed=20.0)

    response = behavior.reply(vehicle, ego)

    assert response.conflict_type is ConflictType.CLOSING_GAP
    assert response.distance_bin is DistanceBin.NEAR
    assert response.gap_trend is GapTrend.CLOSING
    assert behavior.respond(vehicle, ego) == response


def test_background_behavior_returns_a_known_no_conflict_reply() -> None:
    behavior = BackgroundTrafficBehavior(EnvironmentConfig())
    vehicle = SimpleNamespace(position=[130.0, 0.0], speed=20.0)
    ego = SimpleNamespace(position=[100.0, 0.0], speed=20.0)

    response = behavior.reply(vehicle, ego)

    assert response.conflict_type is ConflictType.NO_CONFLICT
    assert not response.is_unknown
    assert response.distance_bin is DistanceBin.FAR
    assert response.gap_trend is GapTrend.STABLE


def test_background_behavior_maintains_speed() -> None:
    behavior = BackgroundTrafficBehavior(EnvironmentConfig())
    vehicle = SimpleNamespace(action=None)

    behavior.before_step(vehicle, SimpleNamespace(speed=20.0), 1 / 15)

    assert vehicle.action == {"acceleration": 0.0, "steering": 0.0}
    assert behavior.intent_label == "maintain"


def test_incoming_merge_behavior_targets_the_ego_lane() -> None:
    behavior = IncomingMergeBehavior(EnvironmentConfig())
    vehicle = SimpleNamespace(target_lane_index=("start", "end", 0))
    actor = ScenarioActor(
        vehicle_id="conflict",
        lane_index=0,
        longitudinal_position=120.0,
        speed=20.0,
        is_conflict_vehicle=True,
        conflict_type=ConflictType.INCOMING_MERGE,
        target_lane_index=1,
        behavior_name="incoming_merge",
    )

    behavior.configure_vehicle(vehicle, actor)

    assert vehicle.target_lane_index == ("start", "end", 1)
    assert behavior.conflict_type is ConflictType.INCOMING_MERGE
    assert behavior.intent_label == "lane_change"
