"""Categorical domain values."""

from enum import IntEnum, StrEnum


class ConflictType(StrEnum):
    """Hidden target-lane conflict type."""

    NO_CONFLICT = "no_conflict"
    CLOSING_GAP = "closing_gap"
    INCOMING_MERGE = "incoming_merge"
    TIME_CRITICAL_MERGE = "time_critical_merge"


class ConflictRole(StrEnum):
    """Whether the primary conflict vehicle starts ahead of or behind the ego."""

    FRONT = "front"
    REAR = "rear"


class NeighborIntent(StrEnum):
    """Hidden intent used by the time-critical merge scenario."""

    YIELD = "yield"
    MAINTAIN = "maintain"
    ACCELERATE = "accelerate"
    LANE_CHANGE = "lane_change"


class TrafficDensity(StrEnum):
    """Named background-traffic levels used by scenario requests."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DistanceBin(IntEnum):
    """Coarse distance category used by compact messages."""

    NEAR = 0
    MEDIUM = 1
    FAR = 2


class GapTrend(IntEnum):
    """Coarse trend category used by compact messages."""

    OPENING = 0
    STABLE = 1
    CLOSING = 2
