"""Physical-state, scenario, and hidden-state value objects."""

from dataclasses import asdict, dataclass
from typing import Any

from .enums import ConflictRole, ConflictType, TrafficDensity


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

    def to_vehicle_state(self) -> VehicleState:
        return VehicleState(
            vehicle_id=self.vehicle_id,
            lane_index=self.lane_index,
            longitudinal_position=self.longitudinal_position,
            speed=self.speed,
            conflict_type=self.conflict_type,
            target_lane_index=self.target_lane_index,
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

    def __post_init__(self) -> None:
        if self.conflict_type is ConflictType.NO_CONFLICT:
            raise ValueError("Controlled scenarios require a real conflict type")
        if self.target_distance <= 0:
            raise ValueError("target_distance must be positive")
        if self.background_vehicle_count < 0:
            raise ValueError("background_vehicle_count must be non-negative")

    @property
    def ego(self) -> ScenarioActor:
        return next(actor for actor in self.actors if actor.vehicle_id == "ego")

    @property
    def conflict_vehicle(self) -> ScenarioActor:
        return next(actor for actor in self.actors if actor.is_conflict_vehicle)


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

    def to_mapping(self) -> dict[str, Any]:
        """Return a JSON-compatible representation for debug artifacts."""

        values = asdict(self)
        values["conflict_type"] = self.conflict_type.value
        values["conflict_role"] = self.conflict_role.value
        values["vehicles"] = [
            {
                **asdict(vehicle),
                "conflict_type": (
                    vehicle.conflict_type.value if vehicle.conflict_type is not None else None
                ),
            }
            for vehicle in self.vehicles
        ]
        return values
