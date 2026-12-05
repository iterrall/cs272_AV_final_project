"""Physical-state, scenario, and hidden-state value objects."""

from dataclasses import asdict, dataclass
from typing import Any

from .enums import ConflictRole, ConflictType, NeighborIntent, TrafficDensity


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Serializable kinematic state used by tests and scenario generation."""

    vehicle_id: str
    lane_index: int
    longitudinal_position: float
    speed: float
    is_ego: bool = False
    conflict_type: ConflictType | None = None
    target_lane_index: int | None = None
    conflict_role: ConflictRole | None = None
    intent: NeighborIntent | None = None

    def __post_init__(self) -> None:
        if not self.vehicle_id:
            raise ValueError("vehicle_id must not be empty")
        if self.lane_index < 0:
            raise ValueError("lane_index must be non-negative")
        if self.speed < 0:
            raise ValueError("speed must be non-negative")


@dataclass(frozen=True, slots=True)
class ScenarioActor:
    """Initial actor specification produced by the scenario generator."""

    vehicle_id: str
    lane_index: int
    longitudinal_position: float
    speed: float
    is_conflict_vehicle: bool = False
    conflict_type: ConflictType | None = None
    target_lane_index: int | None = None
    behavior_name: str = "background"
    conflict_role: ConflictRole | None = None
    intent: NeighborIntent | None = None

    def to_vehicle_state(self) -> VehicleState:
        return VehicleState(
            vehicle_id=self.vehicle_id,
            lane_index=self.lane_index,
            longitudinal_position=self.longitudinal_position,
            speed=self.speed,
            conflict_type=self.conflict_type,
            target_lane_index=self.target_lane_index,
            conflict_role=self.conflict_role,
            intent=self.intent,
        )


@dataclass(frozen=True, slots=True)
class ScenarioLayout:
    """Complete initial layout for one controlled episode."""

    conflict_type: ConflictType
    conflict_role: ConflictRole
    target_lane_index: int
    actors: tuple[ScenarioActor, ...]
    target_distance: float
    relative_speed: float
    background_vehicle_count: int
    traffic_density: TrafficDensity = TrafficDensity.LOW
    front_intent: NeighborIntent | None = None
    rear_intent: NeighborIntent | None = None
    merge_deadline_steps: int | None = None
    merge_window_start_step: int | None = None
    merge_window_end_step: int | None = None

    def __post_init__(self) -> None:
        if self.conflict_type is ConflictType.NO_CONFLICT:
            raise ValueError("Controlled scenarios require a real conflict type")
        if self.target_distance <= 0:
            raise ValueError("target_distance must be positive")
        if self.background_vehicle_count < 0:
            raise ValueError("background_vehicle_count must be non-negative")
        if self.conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            if self.front_intent is None or self.rear_intent is None:
                raise ValueError("Time-critical layouts require front and rear intents")
            if self.merge_deadline_steps is None or self.merge_deadline_steps <= 0:
                raise ValueError("Time-critical layouts require a positive merge deadline")
            if (
                self.merge_window_start_step is None
                or self.merge_window_end_step is None
                or self.merge_window_start_step < 0
                or self.merge_window_end_step < self.merge_window_start_step
                or self.merge_window_end_step > self.merge_deadline_steps
            ):
                raise ValueError("Time-critical merge window is invalid")

    @property
    def ego(self) -> ScenarioActor:
        return next(actor for actor in self.actors if actor.vehicle_id == "ego")

    @property
    def conflict_vehicle(self) -> ScenarioActor:
        for actor in self.actors:
            if actor.is_conflict_vehicle and (
                actor.conflict_role is None or actor.conflict_role is self.conflict_role
            ):
                return actor
        return next(actor for actor in self.actors if actor.is_conflict_vehicle)

    @property
    def front_conflict_vehicle(self) -> ScenarioActor:
        """Return the generated front conflict actor."""

        return next(
            actor
            for actor in self.actors
            if actor.is_conflict_vehicle and actor.conflict_role is ConflictRole.FRONT
        )

    @property
    def rear_conflict_vehicle(self) -> ScenarioActor:
        """Return the generated rear conflict actor."""

        return next(
            actor
            for actor in self.actors
            if actor.is_conflict_vehicle and actor.conflict_role is ConflictRole.REAR
        )

    @property
    def merge_window_start(self) -> int | None:
        """Public scenario-specification name for the window start."""

        return self.merge_window_start_step

    @property
    def merge_window_end(self) -> int | None:
        """Public scenario-specification name for the window end."""

        return self.merge_window_end_step


@dataclass(frozen=True, slots=True)
class HiddenState:
    """Complete simulator state reserved for debugging and oracle evaluation."""

    episode_seed: int
    step: int
    conflict_type: ConflictType
    conflict_role: ConflictRole
    target_lane_index: int
    target_distance: float
    relative_speed: float
    background_vehicle_count: int
    vehicles: tuple[VehicleState, ...]
    front_intent: NeighborIntent | None = None
    rear_intent: NeighborIntent | None = None
    merge_deadline_steps: int | None = None
    merge_window_start_step: int | None = None
    merge_window_end_step: int | None = None

    @property
    def merge_window_start(self) -> int | None:
        """Public scenario-specification name for the window start."""

        return self.merge_window_start_step

    @property
    def merge_window_end(self) -> int | None:
        """Public scenario-specification name for the window end."""

        return self.merge_window_end_step

    def to_mapping(self) -> dict[str, Any]:
        """Return a JSON-compatible representation for debug artifacts."""

        values = asdict(self)
        values["conflict_type"] = self.conflict_type.value
        values["conflict_role"] = self.conflict_role.value
        values["front_intent"] = (
            self.front_intent.value if self.front_intent is not None else None
        )
        values["rear_intent"] = self.rear_intent.value if self.rear_intent is not None else None
        values["merge_window_start"] = self.merge_window_start
        values["merge_window_end"] = self.merge_window_end
        values["vehicles"] = [
            {
                **asdict(vehicle),
                "conflict_type": (
                    vehicle.conflict_type.value if vehicle.conflict_type is not None else None
                ),
                "conflict_role": (
                    vehicle.conflict_role.value if vehicle.conflict_role is not None else None
                ),
                "intent": vehicle.intent.value if vehicle.intent is not None else None,
            }
            for vehicle in self.vehicles
        ]
        return values
