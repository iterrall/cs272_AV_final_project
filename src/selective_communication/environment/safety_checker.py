"""Safety metrics for driving-only scenario validation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.states import VehicleState


@dataclass(frozen=True, slots=True)
class SafetyStatus:
    """Safety facts for one decision step."""

    collision: bool
    minimum_gap: float
    minimum_ttc: float
    gap_violation: bool
    ttc_violation: bool
    lane_change_completed: bool
    safe_lane_change: bool


class SafetyChecker:
    """Compute reproducible gap, TTC, and lane-change outcomes."""

    def __init__(self, config: EnvironmentConfig) -> None:
        self.config = config

    def evaluate_states(
        self,
        ego: VehicleState,
        others: Iterable[VehicleState],
        *,
        target_lane_index: int,
        lane_change_attempted: bool,
        collision: bool = False,
    ) -> SafetyStatus:
        gaps: list[float] = []
        ttcs: list[float] = []
        for other in others:
            if other.lane_index != target_lane_index:
                continue
            longitudinal_delta = other.longitudinal_position - ego.longitudinal_position
            gap = max(0.0, abs(longitudinal_delta) - self.config.vehicle_length)
            gaps.append(gap)

            if longitudinal_delta >= 0:
                closing_speed = ego.speed - other.speed
            else:
                closing_speed = other.speed - ego.speed
            ttcs.append(gap / closing_speed if closing_speed > 0 else float("inf"))

        minimum_gap = min(gaps, default=float("inf"))
        minimum_ttc = min(ttcs, default=float("inf"))
        gap_violation = minimum_gap < self.config.safe_gap_threshold
        ttc_violation = minimum_ttc < self.config.ttc_threshold_seconds
        lane_change_completed = ego.lane_index == target_lane_index
        safe_lane_change = (
            lane_change_attempted
            and lane_change_completed
            and not collision
            and not gap_violation
            and not ttc_violation
        )
        return SafetyStatus(
            collision=collision,
            minimum_gap=minimum_gap,
            minimum_ttc=minimum_ttc,
            gap_violation=gap_violation,
            ttc_violation=ttc_violation,
            lane_change_completed=lane_change_completed,
            safe_lane_change=safe_lane_change,
        )

    def evaluate_vehicles(
        self,
        ego_vehicle: Any,
        other_vehicles: Iterable[Any],
        *,
        target_lane_index: int,
        lane_change_attempted: bool,
    ) -> SafetyStatus:
        """Evaluate HighwayEnv vehicle objects without exposing them to policies."""

        ego_state = self._vehicle_state(ego_vehicle, is_ego=True)
        other_states = tuple(self._vehicle_state(vehicle) for vehicle in other_vehicles)
        return self.evaluate_states(
            ego_state,
            other_states,
            target_lane_index=target_lane_index,
            lane_change_attempted=lane_change_attempted,
            collision=bool(ego_vehicle.crashed),
        )

    @staticmethod
    def _vehicle_state(vehicle: Any, *, is_ego: bool = False) -> VehicleState:
        lane_index = int(vehicle.lane_index[2])
        return VehicleState(
            vehicle_id=str(getattr(vehicle, "vehicle_id", "vehicle")),
            lane_index=lane_index,
            longitudinal_position=float(vehicle.position[0]),
            speed=max(0.0, float(vehicle.speed)),
            is_ego=is_ego,
        )
