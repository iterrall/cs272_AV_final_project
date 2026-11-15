"""Seedable controlled scenario generation."""

from dataclasses import dataclass

import numpy as np

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType
from selective_communication.domain.states import ScenarioActor, ScenarioLayout


@dataclass(frozen=True, slots=True)
class ScenarioRequest:
    """Optional overrides used to create a controlled scenario."""

    conflict_type: ConflictType | None = None
    conflict_role: ConflictRole | None = None
    target_distance: float | None = None
    relative_speed: float | None = None
    background_vehicle_count: int | None = None


class ScenarioGenerator:
    """Generate reproducible initial layouts for controlled episodes."""

    def __init__(self, config: EnvironmentConfig, seed: int | None = None) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)

    def generate(
        self,
        request: ScenarioRequest | None = None,
        *,
        seed: int | None = None,
    ) -> ScenarioLayout:
        """Generate one layout using optional deterministic overrides."""

        request = request or ScenarioRequest()
        rng = np.random.default_rng(seed) if seed is not None else self._rng

        conflict_type = request.conflict_type or self._choose_conflict_type(rng)
        conflict_role = request.conflict_role or self._choose_conflict_role(conflict_type, rng)
        target_distance = (
            request.target_distance
            if request.target_distance is not None
            else float(rng.uniform(*self.config.target_distance_range))
        )
        relative_speed = (
            request.relative_speed
            if request.relative_speed is not None
            else float(rng.uniform(*self.config.relative_speed_range))
        )
        background_count = (
            request.background_vehicle_count
            if request.background_vehicle_count is not None
            else int(rng.choice(self.config.background_vehicle_counts))
        )
        self._validate_override_values(target_distance, background_count)

        ego_position = self.config.ego_initial_position
        conflict_position = (
            ego_position + target_distance
            if conflict_role is ConflictRole.FRONT
            else ego_position - target_distance
        )
        conflict_speed = max(0.0, self.config.ego_speed + relative_speed)

        actors = [
            ScenarioActor(
                vehicle_id="ego",
                lane_index=0,
                longitudinal_position=ego_position,
                speed=self.config.ego_speed,
            ),
            ScenarioActor(
                vehicle_id="conflict",
                lane_index=self.config.target_lane_index,
                longitudinal_position=conflict_position,
                speed=conflict_speed,
                is_conflict_vehicle=True,
                conflict_type=conflict_type,
            ),
        ]

        actors.extend(self._background_actors(background_count, rng, ego_position))
        return ScenarioLayout(
            conflict_type=conflict_type,
            conflict_role=conflict_role,
            target_lane_index=self.config.target_lane_index,
            actors=tuple(actors),
            target_distance=target_distance,
            relative_speed=relative_speed,
            background_vehicle_count=background_count,
        )

    def _choose_conflict_type(
        self,
        rng: np.random.Generator,
    ) -> ConflictType:
        return self.config.conflict_types[int(rng.integers(0, len(self.config.conflict_types)))]

    @staticmethod
    def _choose_conflict_role(
        conflict_type: ConflictType,
        rng: np.random.Generator,
    ) -> ConflictRole:
        if conflict_type is ConflictType.CLOSING_GAP:
            return ConflictRole.REAR
        return ConflictRole.FRONT if int(rng.integers(0, 2)) == 0 else ConflictRole.REAR

    def _validate_override_values(self, target_distance: float, background_count: int) -> None:
        min_distance, max_distance = self.config.target_distance_range
        if not min_distance <= target_distance <= max_distance:
            raise ValueError("target_distance is outside the configured range")
        if background_count not in self.config.background_vehicle_counts:
            raise ValueError("background_vehicle_count is not an allowed density")

    def _background_actors(
        self,
        count: int,
        rng: np.random.Generator,
        ego_position: float,
    ) -> list[ScenarioActor]:
        actors: list[ScenarioActor] = []
        for index in range(count):
            lane_index = int(rng.integers(0, self.config.lanes_count))
            offset = float(rng.uniform(-80.0, 80.0))
            if abs(offset) < 10.0:
                offset += 15.0
            actors.append(
                ScenarioActor(
                    vehicle_id=f"background-{index}",
                    lane_index=lane_index,
                    longitudinal_position=ego_position + offset,
                    speed=max(0.0, self.config.ego_speed + float(rng.uniform(-3.0, 3.0))),
                )
            )
        return actors
