"""Policy-facing observation construction with no hidden intent fields."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.observations import LocalObservation


class ObservationBuilder:
    """Build local kinematic observations without reading intent labels."""

    def __init__(self, config: EnvironmentConfig) -> None:
        self.config = config

    def build(
        self,
        ego_vehicle: Any,
        vehicles: Iterable[Any],
        *,
        background_vehicle_count: int,
    ) -> LocalObservation:
        """Return only observable ego and target-lane kinematics."""

        front_distance = self.config.road_length
        rear_distance = self.config.road_length
        front_relative_speed = 0.0
        rear_relative_speed = 0.0
        for other in vehicles:
            if other is ego_vehicle or other.lane_index[2] != self.config.target_lane_index:
                continue
            longitudinal_delta = float(other.position[0] - ego_vehicle.position[0])
            relative_speed = float(other.speed - ego_vehicle.speed)
            if longitudinal_delta >= 0 and longitudinal_delta < front_distance:
                front_distance = longitudinal_delta
                front_relative_speed = relative_speed
            elif longitudinal_delta < 0 and abs(longitudinal_delta) < rear_distance:
                rear_distance = abs(longitudinal_delta)
                rear_relative_speed = relative_speed

        return LocalObservation(
            ego_speed=float(ego_vehicle.speed),
            ego_lane_index=int(ego_vehicle.lane_index[2]),
            target_lane_index=self.config.target_lane_index,
            target_front_distance=front_distance,
            target_front_relative_speed=front_relative_speed,
            target_rear_distance=rear_distance,
            target_rear_relative_speed=rear_relative_speed,
            background_vehicle_count=background_vehicle_count,
        )
