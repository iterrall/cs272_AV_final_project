"""Structured local observations."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class LocalObservation:
    """Information available to the ego before communication.

    Conflict intent is intentionally absent. The final partial-observation layer
    will further control which vehicles are visible, but this object already keeps
    hidden conflict labels out of the policy-facing representation.
    """

    ego_speed: float
    ego_lane_index: int
    target_lane_index: int
    target_front_distance: float
    target_front_relative_speed: float
    target_rear_distance: float
    target_rear_relative_speed: float
    background_vehicle_count: int

    def to_array(self) -> np.ndarray:
        """Return a stable float32 vector for future neural models."""

        return np.asarray(
            [
                self.ego_speed,
                float(self.ego_lane_index),
                float(self.target_lane_index),
                self.target_front_distance,
                self.target_front_relative_speed,
                self.target_rear_distance,
                self.target_rear_relative_speed,
                float(self.background_vehicle_count),
            ],
            dtype=np.float32,
        )
