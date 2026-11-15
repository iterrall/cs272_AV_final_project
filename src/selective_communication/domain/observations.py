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

    @classmethod
    def from_array(cls, values: np.ndarray) -> "LocalObservation":
        """Reconstruct a local observation from its policy-facing vector."""

        array = np.asarray(values, dtype=np.float32)
        if array.shape != (8,):
            raise ValueError(f"Expected an observation with shape (8,), got {array.shape}")
        return cls(
            ego_speed=float(array[0]),
            ego_lane_index=int(round(float(array[1]))),
            target_lane_index=int(round(float(array[2]))),
            target_front_distance=float(array[3]),
            target_front_relative_speed=float(array[4]),
            target_rear_distance=float(array[5]),
            target_rear_relative_speed=float(array[6]),
            background_vehicle_count=int(round(float(array[7]))),
        )
