"""Communication message value objects."""

from dataclasses import dataclass

from .enums import ConflictType, DistanceBin, GapTrend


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

    def __post_init__(self) -> None:
        if self.is_unknown:
            if self.conflict_type is not ConflictType.NO_CONFLICT:
                raise ValueError("An unknown message cannot contain a conflict type")
            if self.distance_bin is not None or self.gap_trend is not None:
                raise ValueError("An unknown message cannot contain distance or trend")
            return

        if self.distance_bin is None or self.gap_trend is None:
            raise ValueError("Known messages require a distance bin and gap trend")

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

    @property
    def bit_count(self) -> int:
        """Return a fixed-width estimate for the compact message.

        Three categories are represented for each of conflict type, distance, and
        trend. Two bits per field is therefore sufficient, including reserved codes.
        A future protocol can add header/source bits without changing this value.
        """

        return 6
