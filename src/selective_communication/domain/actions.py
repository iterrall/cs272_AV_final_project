"""Project-owned action identifiers.

These values are deliberately independent from HighwayEnv's internal action IDs.
"""

from enum import IntEnum


class DrivingAction(IntEnum):
    """High-level driving actions exposed by the project."""

    KEEP_SPEED = 0
    ACCELERATE = 1
    DECELERATE = 2
    CHANGE_LANE = 3


class RequestAction(IntEnum):
    """Information-request actions for the future communication layer."""

    NO_REQUEST = 0
    ASK_FRONT = 1
    ASK_REAR = 2
