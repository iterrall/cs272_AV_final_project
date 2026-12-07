"""Validated configuration objects."""

from dataclasses import asdict, dataclass
from math import ceil
from typing import Any

from selective_communication.domain.enums import ConflictType


@dataclass(frozen=True, slots=True)
class EnvironmentConfig:
    """Configuration for the controlled Phase 0–9 environment."""

    lanes_count: int = 2
    road_length: float = 500.0
    ego_initial_position: float = 100.0
    ego_speed: float = 20.0
    target_lane_index: int = 1
    target_distance_range: tuple[float, float] = (5.0, 40.0)
    relative_speed_range: tuple[float, float] = (-5.0, 5.0)
    background_vehicle_counts: tuple[int, ...] = (0, 2, 4)
    episode_duration_seconds: float = 40.0
    simulation_frequency: int = 15
    policy_frequency: int = 1
    vehicle_length: float = 5.0
    lane_width: float = 4.0
    lane_change_duration_seconds: float = 2.0
    safe_gap_threshold: float = 8.0
    ttc_threshold_seconds: float = 2.0
    closing_gap_min_relative_speed: float = 1.0
    maximum_behavior_acceleration: float = 3.0
    communication_cost: float = 0.05
    progress_reward_scale: float = 0.1
    lane_change_success_reward: float = 1.0
    collision_penalty: float = 20.0
    ttc_violation_penalty: float = 0.5
    gap_violation_penalty: float = 0.2
    conflict_types: tuple[ConflictType, ...] = (
        ConflictType.CLOSING_GAP,
        ConflictType.INCOMING_MERGE,
    )
    time_critical_episode_duration_seconds: float = 8.0
    merge_deadline_steps: int = 5
    merge_window_start: int = 0
    merge_window_end: int = 5
    successful_merge_reward: float = 10.0
    deadline_failure_penalty: float = 8.0
    unsafe_lane_change_penalty: float = 12.0

    def __post_init__(self) -> None:
        if self.lanes_count != 2:
            raise ValueError("The initial project scenario must contain exactly two lanes")
        if self.road_length <= 0:
            raise ValueError("road_length must be positive")
        if not 0 <= self.target_lane_index < self.lanes_count:
            raise ValueError("target_lane_index must identify an existing lane")
        if self.ego_speed < 0:
            raise ValueError("ego_speed must be non-negative")
        self._validate_range("target_distance_range", self.target_distance_range, positive=True)
        self._validate_range("relative_speed_range", self.relative_speed_range)
        if not self.background_vehicle_counts:
            raise ValueError("background_vehicle_counts must not be empty")
        if any(count < 0 for count in self.background_vehicle_counts):
            raise ValueError("background vehicle counts must be non-negative")
        if self.episode_duration_seconds <= 0:
            raise ValueError("episode_duration_seconds must be positive")
        if self.time_critical_episode_duration_seconds <= 0:
            raise ValueError("time_critical_episode_duration_seconds must be positive")
        if self.merge_deadline_steps <= 0:
            raise ValueError("merge_deadline_steps must be positive")
        if self.merge_window_start < 0:
            raise ValueError("merge_window_start must be non-negative")
        if self.merge_window_end < self.merge_window_start:
            raise ValueError("merge_window_end must not precede the window start")
        if self.merge_window_end > self.merge_deadline_steps:
            raise ValueError("merge_window_end must not exceed the merge deadline")
        if self.simulation_frequency <= 0 or self.policy_frequency <= 0:
            raise ValueError("simulation_frequency and policy_frequency must be positive")
        if self.simulation_frequency < self.policy_frequency:
            raise ValueError("simulation_frequency must be at least policy_frequency")
        if self.vehicle_length <= 0 or self.lane_width <= 0:
            raise ValueError("vehicle_length and lane_width must be positive")
        if self.lane_change_duration_seconds <= 0:
            raise ValueError("lane_change_duration_seconds must be positive")
        required_lane_change_steps = max(
            1,
            ceil(self.lane_change_duration_seconds * self.policy_frequency),
        )
        if self.merge_deadline_steps < self.merge_window_start + required_lane_change_steps:
            raise ValueError(
                "merge_deadline_steps must leave enough policy steps for a "
                "lane change after the merge window opens"
            )
        if int(
            self.time_critical_episode_duration_seconds * self.policy_frequency
        ) < self.merge_deadline_steps:
            raise ValueError(
                "time_critical_episode_duration_seconds must reach the merge deadline"
            )
        if self.safe_gap_threshold <= 0 or self.ttc_threshold_seconds <= 0:
            raise ValueError("safety thresholds must be positive")
        if self.closing_gap_min_relative_speed < 0:
            raise ValueError("closing_gap_min_relative_speed must be non-negative")
        if self.maximum_behavior_acceleration <= 0:
            raise ValueError("maximum_behavior_acceleration must be positive")
        if self.communication_cost < 0:
            raise ValueError("communication_cost must be non-negative")
        if (
            self.progress_reward_scale < 0
            or self.lane_change_success_reward < 0
            or self.collision_penalty < 0
            or self.ttc_violation_penalty < 0
            or self.gap_violation_penalty < 0
            or self.successful_merge_reward < 0
            or self.deadline_failure_penalty < 0
            or self.unsafe_lane_change_penalty < 0
        ):
            raise ValueError("reward magnitudes must be non-negative")
        if not self.conflict_types:
            raise ValueError("At least one conflict type is required")
        if ConflictType.NO_CONFLICT in self.conflict_types:
            raise ValueError("Controlled scenarios require a real conflict type")

    @staticmethod
    def _validate_range(
        name: str,
        values: tuple[float, float],
        *,
        positive: bool = False,
    ) -> None:
        if len(values) != 2 or values[0] > values[1]:
            raise ValueError(f"{name} must contain an ordered (min, max) pair")
        if positive and values[0] <= 0:
            raise ValueError(f"{name} must contain positive values")

    def to_mapping(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping."""

        result = asdict(self)
        result["conflict_types"] = [item.value for item in self.conflict_types]
        result["target_distance_range"] = list(self.target_distance_range)
        result["relative_speed_range"] = list(self.relative_speed_range)
        result["background_vehicle_counts"] = list(self.background_vehicle_counts)
        return result

    @property
    def merge_window_start_step(self) -> int:
        """Backward-compatible name for the configured merge-window start."""

        return self.merge_window_start

    @property
    def merge_window_end_step(self) -> int:
        """Backward-compatible name for the configured merge-window end."""

        return self.merge_window_end

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "EnvironmentConfig":
        """Construct a validated config from JSON/YAML-like data."""

        data = dict(values)
        for key in (
            "target_distance_range",
            "relative_speed_range",
            "background_vehicle_counts",
        ):
            if key in data:
                data[key] = tuple(data[key])
        if "conflict_types" in data:
            data["conflict_types"] = tuple(
                item if isinstance(item, ConflictType) else ConflictType(item)
                for item in data["conflict_types"]
            )
        # Accept the earlier internal spelling while writing the public schema
        # with the concise names used by the scenario specification.
        if "merge_window_start_step" in data and "merge_window_start" not in data:
            data["merge_window_start"] = data.pop("merge_window_start_step")
        if "merge_window_end_step" in data and "merge_window_end" not in data:
            data["merge_window_end"] = data.pop("merge_window_end_step")
        return cls(**data)
