"""Unit tests for Phase 2 domain objects."""

import numpy as np
import pytest

from selective_communication.config.loader import load_environment_config, save_environment_config
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictType, DistanceBin, GapTrend
from selective_communication.domain.messages import Message
from selective_communication.domain.observations import LocalObservation
from selective_communication.domain.states import VehicleState


def test_unknown_message_is_not_a_known_no_conflict_message() -> None:
    unknown = Message.unknown()
    known_negative = Message.no_conflict(DistanceBin.FAR, GapTrend.OPENING)

    assert unknown.is_unknown
    assert not known_negative.is_unknown
    assert unknown != known_negative


def test_known_message_requires_distance_and_trend() -> None:
    with pytest.raises(ValueError, match="distance bin"):
        Message(conflict_type=ConflictType.CLOSING_GAP)


def test_message_has_fixed_width_bit_estimate() -> None:
    assert Message.unknown().bit_count == 6
    assert Message.no_conflict(DistanceBin.NEAR, GapTrend.CLOSING).bit_count==6


def test_message_encoding_round_trips_and_preserves_unknown() -> None:
    messages = (
        Message.unknown(),
        Message.no_conflict(DistanceBin.FAR, GapTrend.OPENING),
        Message(
            conflict_type=ConflictType.CLOSING_GAP,
            distance_bin=DistanceBin.NEAR,
            gap_trend=GapTrend.CLOSING,
        ),
    )

    for message in messages:
        encoded = message.encode()
        assert len(encoded) == message.bit_count
        assert Message.decode(encoded) == message

    assert Message.unknown() != Message.no_conflict(DistanceBin.NEAR,
                                                    GapTrend.STABLE)


def test_local_observation_has_stable_float_vector() -> None:
    observation = LocalObservation(
        ego_speed=20.0,
        ego_lane_index=0,
        target_lane_index=1,
        target_front_distance=30.0,
        target_front_relative_speed=-2.0,
        target_rear_distance=12.0,
        target_rear_relative_speed=3.0,
        background_vehicle_count=2,
    )

    result = observation.to_array()

    assert result.dtype == np.float32
    assert result.shape == (8,)
    np.testing.assert_allclose(result[:4], [20.0, 0.0, 1.0, 30.0])


def test_environment_config_round_trips_through_mapping() -> None:
    config = EnvironmentConfig()
    restored = EnvironmentConfig.from_mapping(config.to_mapping())

    assert restored == config


def test_environment_config_can_be_saved_and_loaded(tmp_path) -> None:
    path = tmp_path / "config.json"
    config = EnvironmentConfig(episode_duration_seconds=3.0)

    save_environment_config(config, path)

    assert load_environment_config(path) == config


def test_environment_config_rejects_invalid_lane_count() -> None:
    with pytest.raises(ValueError, match="exactly two lanes"):
        EnvironmentConfig(lanes_count=3)


def test_vehicle_state_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        VehicleState("vehicle", lane_index=0, longitudinal_position=0.0, speed=-1.0)
