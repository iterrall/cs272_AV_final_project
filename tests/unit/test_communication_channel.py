"""Unit tests for request limits, truthful replies, and communication cost."""

import pytest

from selective_communication.domain.actions import RequestAction
from selective_communication.domain.enums import ConflictRole, ConflictType, DistanceBin, GapTrend
from selective_communication.domain.messages import Message
from selective_communication.environment.communication_channel import (
    CommunicationChannel,
    NeighborResponse,
    RequestLimitError,
)


class FakeNeighborProvider:
    def __init__(self) -> None:
        self.requests: list[RequestAction] = []

    def query_neighbor(self, request_action: RequestAction) -> NeighborResponse:
        self.requests.append(request_action)
        if request_action is RequestAction.ASK_FRONT:
            return NeighborResponse(
                role=ConflictRole.FRONT,
                vehicle_id="front",
                message=Message.no_conflict(DistanceBin.FAR, GapTrend.STABLE),
            )
        return NeighborResponse(
            role=ConflictRole.REAR,
            vehicle_id="rear",
            message=Message(
                conflict_type=ConflictType.CLOSING_GAP,
                distance_bin=DistanceBin.NEAR,
                gap_trend=GapTrend.CLOSING,
            ),
        )


def test_no_request_returns_unknown_without_cost_or_bits() -> None:
    provider = FakeNeighborProvider()
    channel = CommunicationChannel(provider, request_cost=0.25)
    channel.begin_decision_window()

    result = channel.request(RequestAction.NO_REQUEST)

    assert result.message.is_unknown
    assert result.cost == 0.0
    assert result.transmitted_bits == 0
    assert provider.requests == []


@pytest.mark.parametrize(
    ("action", "role", "vehicle_id", "conflict_type"),
    [
        (RequestAction.ASK_FRONT, ConflictRole.FRONT, "front",
         ConflictType.NO_CONFLICT),
        (RequestAction.ASK_REAR, ConflictRole.REAR, "rear",
         ConflictType.CLOSING_GAP),
    ],
)
def test_each_request_returns_the_matching_truthful_neighbor(
    action: RequestAction,
    role: ConflictRole,
    vehicle_id: str,
    conflict_type: ConflictType,
) -> None:
    provider = FakeNeighborProvider()
    channel = CommunicationChannel(provider, request_cost=0.25)
    channel.begin_decision_window()

    result = channel.request(action)

    assert result.queried_vehicle_id == vehicle_id
    assert provider.requests == [action]
    assert result.message.conflict_type is conflict_type
    assert result.cost == 0.25
    assert result.transmitted_bits == 6
    assert result.request_action is action
    assert role in (ConflictRole.FRONT, ConflictRole.REAR)


def test_second_request_in_one_decision_window_is_rejected() -> None:
    channel = CommunicationChannel(FakeNeighborProvider(), request_cost=0.25)
    channel.begin_decision_window()
    channel.request(RequestAction.ASK_FRONT)

    with pytest.raises(RequestLimitError, match="At most one request"):
        channel.request(RequestAction.ASK_REAR)

    channel.begin_decision_window()
    assert (channel.request(RequestAction.ASK_REAR).request_action is
            RequestAction.ASK_REAR)
