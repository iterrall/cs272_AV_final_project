"""Explicit oracle access kept outside normal policy inputs."""

from __future__ import annotations

from typing import Protocol

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictType, DistanceBin, GapTrend
from selective_communication.domain.messages import Message
from selective_communication.domain.states import HiddenState


class HiddenStateSource(Protocol):
    """Small interface implemented by an explicitly debug-enabled environment."""

    def debug_hidden_state(self) -> HiddenState:
        """Return complete hidden state for oracle evaluation only."""


class OracleInformationProvider:
    """Provide simulator truth only to an oracle experiment or oracle planner."""

    def __init__(self, source: HiddenStateSource, config: EnvironmentConfig) -> None:
        self.source = source
        self.config = config

    def hidden_state(self) -> HiddenState:
        """Read hidden state through the explicit oracle boundary."""

        return self.source.debug_hidden_state()

    def conflict_message(self) -> Message:
        """Convert true conflict information into a free oracle message."""

        hidden = self.hidden_state()
        if hidden.conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            intent = hidden.front_intent or hidden.rear_intent
            if intent is None:
                raise RuntimeError("Time-critical hidden state has no neighbor intent")
            return Message.time_critical(intent)
        if hidden.target_distance <= self.config.safe_gap_threshold:
            distance_bin = DistanceBin.NEAR
        elif hidden.target_distance <= 2 * self.config.safe_gap_threshold:
            distance_bin = DistanceBin.MEDIUM
        else:
            distance_bin = DistanceBin.FAR
        if hidden.relative_speed > 1e-6:
            gap_trend = GapTrend.CLOSING
        elif hidden.relative_speed < -1e-6:
            gap_trend = GapTrend.OPENING
        else:
            gap_trend = GapTrend.STABLE
        return Message(
            conflict_type=hidden.conflict_type,
            distance_bin=distance_bin,
            gap_trend=gap_trend,
        )

    def intent_messages(self) -> tuple[Message, Message]:
        """Return front and rear truth for an explicit oracle experiment."""

        hidden = self.hidden_state()
        if hidden.front_intent is None or hidden.rear_intent is None:
            raise ValueError("The current hidden state does not contain paired intents")
        return (
            Message.time_critical(hidden.front_intent),
            Message.time_critical(hidden.rear_intent),
        )
