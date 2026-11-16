"""Budgeted request/reply communication between the ego and neighbors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from selective_communication.domain.actions import RequestAction
from selective_communication.domain.enums import ConflictRole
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
        )
        return self._last_result
