"""Communication message value objects and fixed-width encoding."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from .enums import ConflictType, DistanceBin, GapTrend, NeighborIntent


@dataclass(frozen=True, slots=True)
class Message:
    """A compact, truthful response from a queried vehicle.

    ``UNKNOWN_MESSAGE`` is represented separately from ``NO_CONFLICT`` by setting
    ``is_unknown``. This distinction is essential: not asking is not evidence that
    no conflict exists.
    """

    conflict_type: ConflictType
    distance_bin: DistanceBin | None = None
    gap_trend: GapTrend | None = None
    is_unknown: bool = False
    intent: NeighborIntent | None = None

    ENCODED_WIDTH: ClassVar[int] = 6
    _CONFLICT_CODES: ClassVar[dict[ConflictType, int]] = {
        ConflictType.NO_CONFLICT: 0,
        ConflictType.CLOSING_GAP: 1,
        ConflictType.INCOMING_MERGE: 2,
    }
    _INTENT_CODES: ClassVar[dict[NeighborIntent, int]] = {
        NeighborIntent.YIELD: 0,
        NeighborIntent.MAINTAIN: 1,
        NeighborIntent.ACCELERATE: 2,
        NeighborIntent.LANE_CHANGE: 3,
    }
    _DISTANCE_CODES: ClassVar[dict[DistanceBin, int]] = {
        DistanceBin.NEAR: 0,
        DistanceBin.MEDIUM: 1,
        DistanceBin.FAR: 2,
    }
    _TREND_CODES: ClassVar[dict[GapTrend, int]] = {
        GapTrend.OPENING: 0,
        GapTrend.STABLE: 1,
        GapTrend.CLOSING: 2,
    }

    def __post_init__(self) -> None:
        if self.is_unknown:
            if self.conflict_type is not ConflictType.NO_CONFLICT:
                raise ValueError("An unknown message cannot contain a conflict type")
            if (
                self.distance_bin is not None
                or self.gap_trend is not None
                or self.intent is not None
            ):
                raise ValueError("An unknown message cannot contain distance, trend, or intent")
            return

        if self.conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            if self.intent is None:
                raise ValueError("Time-critical merge messages require an intent")
            if self.distance_bin is not None or self.gap_trend is not None:
                raise ValueError("Time-critical merge messages do not use distance or trend")
            return

        if self.distance_bin is None or self.gap_trend is None:
            raise ValueError("Known messages require a distance bin and gap trend")
        if self.intent is not None:
            raise ValueError("Only time-critical merge messages may contain an intent")

    @classmethod
    def unknown(cls) -> "Message":
        """Return the message observed when no query was made."""

        return cls(conflict_type=ConflictType.NO_CONFLICT, is_unknown=True)

    @classmethod
    def no_conflict(
        cls,
        distance_bin: DistanceBin,
        gap_trend: GapTrend,
    ) -> "Message":
        """Return a known negative response from a queried vehicle."""

        return cls(
            conflict_type=ConflictType.NO_CONFLICT,
            distance_bin=distance_bin,
            gap_trend=gap_trend,
        )

    @classmethod
    def time_critical(cls, intent: NeighborIntent | str) -> "Message":
        """Return a truthful compact reply carrying one hidden merge intent."""

        return cls(
            conflict_type=ConflictType.TIME_CRITICAL_MERGE,
            intent=(intent if isinstance(intent, NeighborIntent) else NeighborIntent(intent)),
        )

    @property
    def bit_count(self) -> int:
        """Return a fixed-width estimate for the compact message.

        Two bits are allocated to each of conflict type, distance, and trend. The
        conflict code ``3`` is reserved for unknown messages and the
        time-critical merge extension. Unknown uses distance code ``0`` while a
        time-critical reply uses distance code ``3`` and stores its intent in
        the trend field. This preserves the six-bit format used by earlier
        datasets while adding four intent values.
        """

        return self.ENCODED_WIDTH

    def encode(self) -> tuple[int, ...]:
        """Encode this message as a fixed-width six-bit tuple."""

        if self.is_unknown:
            conflict_code, distance_code, trend_code = 3, 0, 0
        elif self.conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            conflict_code, distance_code = 3, 3
            trend_code = self._INTENT_CODES[self.intent]
        else:
            conflict_code = self._CONFLICT_CODES[self.conflict_type]
            distance_code = self._DISTANCE_CODES[self.distance_bin]
            trend_code = self._TREND_CODES[self.gap_trend]
        packed = (conflict_code << 4) | (distance_code << 2) | trend_code
        return tuple((packed >> shift) & 1 for shift in range(self.ENCODED_WIDTH - 1, -1, -1))

    @classmethod
    def decode(cls, bits: Iterable[int]) -> "Message":
        """Decode a fixed-width message tuple produced by :meth:`encode`."""

        values = tuple(int(bit) for bit in bits)
        if len(values) != cls.ENCODED_WIDTH or any(bit not in (0, 1) for bit in values):
            raise ValueError(f"Expected {cls.ENCODED_WIDTH} binary message bits")
        packed = 0
        for bit in values:
            packed = (packed << 1) | bit
        conflict_code = (packed >> 4) & 0b11
        distance_code = (packed >> 2) & 0b11
        trend_code = packed & 0b11
        if conflict_code == 3:
            if distance_code == 0 and trend_code == 0:
                return cls.unknown()
            if distance_code == 3:
                try:
                    intent = next(
                        item for item, code in cls._INTENT_CODES.items() if code == trend_code
                    )
                except StopIteration as error:
                    raise ValueError("Message contains a reserved intent code") from error
                return cls.time_critical(intent)
            raise ValueError("Message contains a reserved conflict category code")
        try:
            conflict_type = next(
                item for item, code in cls._CONFLICT_CODES.items() if code == conflict_code
            )
            distance_bin = next(
                item for item, code in cls._DISTANCE_CODES.items() if code == distance_code
            )
            gap_trend = next(item for item, code in cls._TREND_CODES.items() if code == trend_code)
        except StopIteration as error:
            raise ValueError("Message contains a reserved category code") from error
        return cls(
            conflict_type=conflict_type,
            distance_bin=distance_bin,
            gap_trend=gap_trend,
        )

    def to_mapping(self) -> dict[str, str | bool | None]:
        """Return a serializable representation for metrics and logs."""

        return {
            "conflict_type": self.conflict_type.value,
            "distance_bin": self.distance_bin.name if self.distance_bin is not None else None,
            "gap_trend": self.gap_trend.name if self.gap_trend is not None else None,
            "is_unknown": self.is_unknown,
            "intent": self.intent.value if self.intent is not None else None,
        }
