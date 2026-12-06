"""Budgeted request/reply communication between the ego and neighbors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from selective_communication.domain.actions import RequestAction
from selective_communication.domain.enums import ConflictRole, ConflictType, NeighborIntent
from selective_communication.domain.messages import Message


class RequestLimitError(RuntimeError):
    """Raised when a second request is attempted in one decision window."""


@dataclass(frozen=True, slots=True)
class NeighborResponse:
    """A response tied to the front or rear neighbor that answered."""

    role: ConflictRole
    vehicle_id: str | None
    message: Message


class NeighborQueryProvider(Protocol):
    """Dependency required by the channel to resolve a requested neighbor."""

    def query_neighbor(self, request_action: RequestAction) -> NeighborResponse:
        """Return a truthful response without changing physical state."""


@dataclass(frozen=True, slots=True)
class CommunicationResult:
    """Outcome of one request decision."""

    request_action: RequestAction
    message: Message
    cost: float
    transmitted_bits: int
    queried_vehicle_id: str | None
    requested_slots: int = 0
    full_communication: bool = False
    responses: tuple[NeighborResponse, ...] = ()

    @property
    def messages_by_role(self) -> dict[ConflictRole, Message]:
        """Return all replies for the full-communication benchmark."""

        return {response.role: response.message for response in self.responses}


class CommunicationChannel:
    """Enforce the one-request budget and apply communication cost once."""

    def __init__(self, provider: NeighborQueryProvider, *, request_cost: float) -> None:
        if request_cost < 0:
            raise ValueError("request_cost must be non-negative")
        self.provider = provider
        self.request_cost = float(request_cost)
        self._decision_made = False
        self._last_result: CommunicationResult | None = None

    @property
    def last_result(self) -> CommunicationResult | None:
        return self._last_result

    def begin_decision_window(self) -> None:
        """Allow exactly one request decision for the next environment step."""

        self._decision_made = False
        self._last_result = None

    def request(self, request_action: RequestAction | int) -> CommunicationResult:
        """Return UNKNOWN_MESSAGE or a truthful front/rear response."""

        if self._decision_made:
            raise RequestLimitError("At most one request is allowed per decision window")
        try:
            action = RequestAction(int(request_action))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid request action: {request_action}") from error

        self._decision_made = True
        if action is RequestAction.NO_REQUEST:
            self._last_result = CommunicationResult(
                request_action=action,
                message=Message.unknown(),
                cost=0.0,
                transmitted_bits=0,
                queried_vehicle_id=None,
                requested_slots=0,
            )
            return self._last_result

        response = self.provider.query_neighbor(action)
        expected_role = {
            RequestAction.ASK_FRONT: ConflictRole.FRONT,
            RequestAction.ASK_REAR: ConflictRole.REAR,
        }[action]
        if response.role is not expected_role:
            raise ValueError("Neighbor provider returned a mismatched response role")
        self._last_result = CommunicationResult(
            request_action=action,
            message=response.message,
            cost=self.request_cost,
            transmitted_bits=response.message.bit_count,
            queried_vehicle_id=response.vehicle_id,
            requested_slots=1,
        )
        return self._last_result

    def request_all(self) -> CommunicationResult:
        """Query both slots for the explicit full-communication benchmark.

        This operation is intentionally separate from :meth:`request`.  The
        normal request API still permits only one front/rear query.  The
        benchmark receives both truthful replies and is charged once per
        transmitted message, making its relaxed information access visible in
        the recorded cost and bit metrics.
        """

        if self._decision_made:
            raise RequestLimitError("At most one communication transaction is allowed")
        self._decision_made = True
        responses = (
            self.provider.query_neighbor(RequestAction.ASK_FRONT),
            self.provider.query_neighbor(RequestAction.ASK_REAR),
        )
        message = self.aggregate_messages(responses)
        self._last_result = CommunicationResult(
            request_action=RequestAction.NO_REQUEST,
            message=message,
            cost=self.request_cost * len(responses),
            transmitted_bits=sum(response.message.bit_count for response in responses),
            queried_vehicle_id=None,
            requested_slots=len(responses),
            full_communication=True,
            responses=responses,
        )
        return self._last_result

    @staticmethod
    def aggregate_messages(responses: tuple[NeighborResponse, ...]) -> Message:
        """Create a conservative scalar summary for single-message planners.

        The full-communication channel preserves every response in
        :attr:`CommunicationResult.responses`.  This summary exists only for
        planners whose model was trained with the legacy six-bit, single-message
        input.  Time-critical replies need an explicit priority because their
        distance and trend fields are intentionally empty; selecting by those
        fields previously made the result depend on response order and silently
        discarded the rear intent.
        """

        known = [response.message for response in responses if not response.message.is_unknown]
        if not known:
            return Message.unknown()

        time_critical = [
            message
            for message in known
            if message.conflict_type is ConflictType.TIME_CRITICAL_MERGE
        ]
        if time_critical:
            # A scalar fallback cannot encode both intents.  Prefer the most
            # conservative intent so a planner that only consumes ``message``
            # does not accidentally treat an aggressive neighbor as benign.
            intent_priority = {
                NeighborIntent.ACCELERATE: 0,
                NeighborIntent.LANE_CHANGE: 0,
                NeighborIntent.MAINTAIN: 1,
                NeighborIntent.YIELD: 2,
            }
            return min(
                time_critical,
                key=lambda message: intent_priority[message.intent],
            )

        conflicts = [
            message
            for message in known
            if message.conflict_type is not ConflictType.NO_CONFLICT
        ]
        candidates = conflicts or known
        # Conflict replies take precedence.  Ties are resolved by the compact
        # enum values, which keeps this deterministic without hidden state.
        selected = min(
            candidates,
            key=lambda message: (
                message.distance_bin.value if message.distance_bin is not None else 99,
                message.gap_trend.value if message.gap_trend is not None else 99,
                message.conflict_type.value,
            ),
        )
        return selected

    # Keep the old private name available for notebooks created before the
    # public summary method was introduced.
    _aggregate_messages = aggregate_messages
