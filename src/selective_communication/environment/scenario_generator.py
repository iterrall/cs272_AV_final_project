"""Seedable controlled scenario generation."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import (
    ConflictRole,
    ConflictType,
    NeighborIntent,
    TrafficDensity,
)
from selective_communication.domain.states import ScenarioActor, ScenarioLayout


@dataclass(frozen=True, slots=True)
class ScenarioRequest:
    """Optional overrides used to create a controlled scenario."""

    conflict_type: ConflictType | None = None
    conflict_role: ConflictRole | None = None
    target_distance: float | None = None
    relative_speed: float | None = None
    background_vehicle_count: int | None = None
    traffic_density: TrafficDensity | str | None = None
    front_intent: NeighborIntent | str | None = None
    rear_intent: NeighborIntent | str | None = None
    merge_deadline_steps: int | None = None
    merge_window_start: int | None = None
    merge_window_end: int | None = None
    # Legacy aliases retained for notebooks created during the first extension.
    merge_window_start_step: int | None = None
    merge_window_end_step: int | None = None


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
        if not isinstance(conflict_type, ConflictType):
            conflict_type = ConflictType(conflict_type)
        conflict_role = request.conflict_role or self._choose_conflict_role(conflict_type, rng)
        if not isinstance(conflict_role, ConflictRole):
            conflict_role = ConflictRole(conflict_role)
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
        density, background_count = self._resolve_traffic_density(
            request,
            background_count,
        )
        self._validate_override_values(target_distance, background_count)

        if conflict_type is ConflictType.CLOSING_GAP and conflict_role is not ConflictRole.REAR:
            raise ValueError("closing_gap scenarios require a rear conflict vehicle")

        ego_position = self.config.ego_initial_position
        conflict_speed = max(0.0, self.config.ego_speed + relative_speed)

        if conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            return self._time_critical_layout(
                request=request,
                rng=rng,
                conflict_role=conflict_role,
                target_distance=target_distance,
                relative_speed=relative_speed,
                background_count=background_count,
                density=density,
                ego_position=ego_position,
                conflict_speed=conflict_speed,
            )

        conflict_position = (
            ego_position + target_distance
            if conflict_role is ConflictRole.FRONT
            else ego_position - target_distance
        )

        if conflict_type is ConflictType.INCOMING_MERGE:
            conflict_lane_index = 1 - self.config.target_lane_index
            conflict_target_lane_index: int | None = self.config.target_lane_index
            behavior_name = "incoming_merge"
        else:
            conflict_lane_index = self.config.target_lane_index
            conflict_target_lane_index = None
            behavior_name = "closing_gap"

        actors = [
            ScenarioActor(
                vehicle_id="ego",
                lane_index=0,
                longitudinal_position=ego_position,
                speed=self.config.ego_speed,
            ),
            ScenarioActor(
                vehicle_id="conflict",
                lane_index=conflict_lane_index,
                longitudinal_position=conflict_position,
                speed=conflict_speed,
                is_conflict_vehicle=True,
                conflict_type=conflict_type,
                target_lane_index=conflict_target_lane_index,
                behavior_name=behavior_name,
                conflict_role=conflict_role,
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
            traffic_density=density,
        )

    def _time_critical_layout(
        self,
        *,
        request: ScenarioRequest,
        rng: np.random.Generator,
        conflict_role: ConflictRole,
        target_distance: float,
        relative_speed: float,
        background_count: int,
        density: TrafficDensity,
        ego_position: float,
        conflict_speed: float,
    ) -> ScenarioLayout:
        """Create paired front/rear actors with geometry independent of intent."""

        front_intent = self._intent_or_random(request.front_intent, rng)
        rear_intent = self._intent_or_random(request.rear_intent, rng)
        deadline_was_overridden = request.merge_deadline_steps is not None
        deadline = (
            self.config.merge_deadline_steps
            if not deadline_was_overridden
            else int(request.merge_deadline_steps)
        )
        requested_window_start = (
            request.merge_window_start
            if request.merge_window_start is not None
            else request.merge_window_start_step
        )
        window_start = (
            self.config.merge_window_start
            if requested_window_start is None
            else int(requested_window_start)
        )
        requested_window_end = (
            request.merge_window_end
            if request.merge_window_end is not None
            else request.merge_window_end_step
        )
        window_end = (
            deadline
            if requested_window_end is None and deadline_was_overridden
            else self.config.merge_window_end_step
            if requested_window_end is None
            else int(requested_window_end)
        )
        if deadline <= 0:
            raise ValueError("merge_deadline_steps must be positive")
        if window_start < 0 or window_end < window_start or window_end > deadline:
            raise ValueError("merge window must lie within the merge deadline")
        required_lane_change_steps = max(
            1,
            ceil(
                self.config.lane_change_duration_seconds
                * self.config.policy_frequency
            ),
        )
        if deadline < window_start + required_lane_change_steps:
            raise ValueError(
                "merge_deadline_steps must leave enough policy steps for a "
                "lane change after the merge window opens"
            )
        if int(
            self.config.time_critical_episode_duration_seconds
            * self.config.policy_frequency
        ) < deadline:
            raise ValueError(
                "time_critical_episode_duration_seconds must reach the merge deadline"
            )

        target_lane = self.config.target_lane_index
        actors = [
            ScenarioActor(
                vehicle_id="ego",
                lane_index=0,
                longitudinal_position=ego_position,
                speed=self.config.ego_speed,
            ),
            ScenarioActor(
                vehicle_id="conflict-front",
                lane_index=target_lane,
                longitudinal_position=ego_position + target_distance,
                speed=conflict_speed,
                is_conflict_vehicle=True,
                conflict_type=ConflictType.TIME_CRITICAL_MERGE,
                behavior_name="time_critical_merge",
                conflict_role=ConflictRole.FRONT,
                intent=front_intent,
            ),
            ScenarioActor(
                vehicle_id="conflict-rear",
                lane_index=target_lane,
                longitudinal_position=ego_position - target_distance,
                speed=conflict_speed,
                is_conflict_vehicle=True,
                conflict_type=ConflictType.TIME_CRITICAL_MERGE,
                behavior_name="time_critical_merge",
                conflict_role=ConflictRole.REAR,
                intent=rear_intent,
            ),
        ]
        actors.extend(self._background_actors(background_count, rng, ego_position))
        return ScenarioLayout(
            conflict_type=ConflictType.TIME_CRITICAL_MERGE,
            conflict_role=conflict_role,
            target_lane_index=target_lane,
            actors=tuple(actors),
            target_distance=target_distance,
            relative_speed=relative_speed,
            background_vehicle_count=background_count,
            traffic_density=density,
            front_intent=front_intent,
            rear_intent=rear_intent,
            merge_deadline_steps=deadline,
            merge_window_start_step=window_start,
            merge_window_end_step=window_end,
        )

    @staticmethod
    def _intent_or_random(
        intent: NeighborIntent | str | None,
        rng: np.random.Generator,
    ) -> NeighborIntent:
        if intent is not None:
            return intent if isinstance(intent, NeighborIntent) else NeighborIntent(intent)
        values = tuple(NeighborIntent)
        return values[int(rng.integers(0, len(values)))]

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

    def _resolve_traffic_density(
        self,
        request: ScenarioRequest,
        background_count: int,
    ) -> tuple[TrafficDensity, int]:
        """Resolve a named density into the configured exact vehicle count."""

        if request.traffic_density is not None:
            try:
                density = TrafficDensity(request.traffic_density)
            except ValueError as error:
                raise ValueError("traffic_density must be low, medium, or high") from error
            density_count = self._count_for_density(density)
            if request.background_vehicle_count is not None and background_count != density_count:
                raise ValueError("traffic_density conflicts with background_vehicle_count")
            return density, density_count

        return self._density_for_count(background_count), background_count

    def _count_for_density(self, density: TrafficDensity) -> int:
        counts = self.config.background_vehicle_counts
        index = {
            TrafficDensity.LOW: 0,
            TrafficDensity.MEDIUM: min(1, len(counts) - 1),
            TrafficDensity.HIGH: len(counts) - 1,
        }[density]
        return int(counts[index])

    def _density_for_count(self, count: int) -> TrafficDensity:
        for density in TrafficDensity:
            if count == self._count_for_density(density):
                return density
        # The caller validates the count immediately after resolving the name.
        # Returning the nearest semantic bucket keeps its eventual validation
        # error focused on the invalid configured count.
        return TrafficDensity.HIGH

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
                    behavior_name="background",
                )
            )
        return actors
