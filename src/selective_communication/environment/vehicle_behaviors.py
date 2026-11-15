"""Neighbor-vehicle behavior strategies for the controlled scenarios."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictType, DistanceBin, GapTrend
from selective_communication.domain.messages import Message
from selective_communication.domain.states import ScenarioActor


class NeighborBehavior(ABC):
    """Strategy interface for non-ego vehicle dynamics.

    A behavior is part of the environment, not a learned policy. Its response
    must be based on hidden simulator state and querying it must not change the
    physical transition.
    """

    name = "neighbor"

    def __init__(self, config: EnvironmentConfig) -> None:
        self.config = config

    @property
    @abstractmethod
    def conflict_type(self) -> ConflictType | None:
        """Return the hidden conflict type represented by this behavior."""

    @property
    @abstractmethod
    def intent_label(self) -> str:
        """Return a debug-only semantic intent label."""

    def configure_vehicle(self, vehicle: Any, actor: ScenarioActor) -> None:
        """Configure a newly created HighwayEnv vehicle."""

        del vehicle, actor

    def reply(self, vehicle: Any, ego_vehicle: Any) -> Message:
        """Return the truthful compact response this neighbor would send."""

        distance = max(
            0.0,
            abs(float(vehicle.position[0] - ego_vehicle.position[0])) - self.config.vehicle_length,
        )
        if distance <= self.config.safe_gap_threshold:
            distance_bin = DistanceBin.NEAR
        elif distance <= 2 * self.config.safe_gap_threshold:
            distance_bin = DistanceBin.MEDIUM
        else:
            distance_bin = DistanceBin.FAR

        longitudinal_delta = float(vehicle.position[0] - ego_vehicle.position[0])
        closing_speed = (
            ego_vehicle.speed - vehicle.speed
            if longitudinal_delta >= 0
            else vehicle.speed - ego_vehicle.speed
        )
        if closing_speed > 1e-6:
            gap_trend = GapTrend.CLOSING
        elif closing_speed < -1e-6:
            gap_trend = GapTrend.OPENING
        else:
            gap_trend = GapTrend.STABLE

        if self.conflict_type is None:
            return Message.no_conflict(distance_bin, gap_trend)
        return Message(
            conflict_type=self.conflict_type,
            distance_bin=distance_bin,
            gap_trend=gap_trend,
        )

    def respond(self, vehicle: Any, ego_vehicle: Any) -> Message:
        """Alias for request-policy code that models a response transaction."""

        return self.reply(vehicle, ego_vehicle)

    @abstractmethod
    def before_step(self, vehicle: Any, ego_vehicle: Any, dt: float) -> None:
        """Set the vehicle's action before a simulator substep."""


class ClosingGapBehavior(NeighborBehavior):
    """A rear vehicle that approaches the ego vehicle at a controlled rate."""

    name = "closing_gap"

    @property
    def conflict_type(self) -> ConflictType:
        return ConflictType.CLOSING_GAP

    @property
    def intent_label(self) -> str:
        return "accelerate"

    def before_step(self, vehicle: Any, ego_vehicle: Any, dt: float) -> None:
        del dt
        target_speed = ego_vehicle.speed + self.config.closing_gap_min_relative_speed
        acceleration = np.clip(
            target_speed - vehicle.speed,
            -self.config.maximum_behavior_acceleration,
            self.config.maximum_behavior_acceleration,
        )
        vehicle.action = {"acceleration": float(acceleration), "steering": 0.0}


class IncomingMergeBehavior(NeighborBehavior):
    """A vehicle whose hidden intent is to enter the ego's target lane."""

    name = "incoming_merge"

    @property
    def conflict_type(self) -> ConflictType:
        return ConflictType.INCOMING_MERGE

    @property
    def intent_label(self) -> str:
        return "lane_change"

    def configure_vehicle(self, vehicle: Any, actor: ScenarioActor) -> None:
        if actor.target_lane_index is None or not hasattr(vehicle, "target_lane_index"):
            raise ValueError("Incoming merge vehicles require a target lane")
        vehicle.target_lane_index = (
            "start",
            "end",
            actor.target_lane_index,
        )

    def before_step(self, vehicle: Any, ego_vehicle: Any, dt: float) -> None:
        del ego_vehicle, dt
        # ControlledVehicle recomputes steering toward target_lane_index in
        # Road.act(). Keeping this method explicit documents the behavior
        # boundary and allows future merge timing controls.
        if hasattr(vehicle, "target_lane_index"):
            vehicle.target_lane_index = vehicle.target_lane_index


class BackgroundTrafficBehavior(NeighborBehavior):
    """A background vehicle that maintains approximately constant speed."""

    name = "background"

    @property
    def conflict_type(self) -> None:
        return None

    @property
    def intent_label(self) -> str:
        return "maintain"

    def before_step(self, vehicle: Any, ego_vehicle: Any, dt: float) -> None:
        del ego_vehicle, dt
        vehicle.action = {"acceleration": 0.0, "steering": 0.0}


def behavior_for_actor(actor: ScenarioActor, config: EnvironmentConfig) -> NeighborBehavior:
    """Create the behavior strategy declared by a scenario actor."""

    behaviors = {
        "closing_gap": ClosingGapBehavior,
        "incoming_merge": IncomingMergeBehavior,
        "background": BackgroundTrafficBehavior,
    }
    try:
        return behaviors[actor.behavior_name](config)
    except KeyError as error:
        raise ValueError(f"Unknown behavior: {actor.behavior_name}") from error
