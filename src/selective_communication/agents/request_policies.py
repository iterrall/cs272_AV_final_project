"""Policy-safe request policies for the Phase 10 baseline suite.

Request policies receive only the local observation.  They do not receive an
environment, a scenario layout, debug information, or the previous hidden
state.  The full-communication baseline is represented as an explicit
benchmark decision so it cannot accidentally weaken the normal one-request
channel used by learned policies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import RequestAction
from selective_communication.domain.observations import LocalObservation


@dataclass(frozen=True, slots=True)
class CommunicationDecision:
    """One request-policy decision before the physical driving step."""

    request_action: RequestAction = RequestAction.NO_REQUEST
    full_communication: bool = False

    def __post_init__(self) -> None:
        if self.full_communication and self.request_action is not RequestAction.NO_REQUEST:
            raise ValueError("Full communication cannot be combined with a single query")

    @classmethod
    def no_request(cls) -> CommunicationDecision:
        """Return the ordinary no-request action."""

        return cls()

    @classmethod
    def request(cls, action: RequestAction | int) -> CommunicationDecision:
        """Return one ordinary front/rear request."""

        request_action = RequestAction(int(action))
        if request_action is RequestAction.NO_REQUEST:
            return cls.no_request()
        return cls(request_action=request_action)

    @classmethod
    def full_information(cls) -> CommunicationDecision:
        """Return the explicit full-communication benchmark decision."""

        return cls(full_communication=True)


class RequestPolicy(Protocol):
    """Interface shared by baseline and future learned request policies."""

    name: str

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        """Choose communication access from public local information only."""


class BaseRequestPolicy(ABC):
    """Convenience base class that validates policy outputs at one boundary."""

    name = "request_policy"

    def __call__(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        return self.select_request(observation, rng)

    @abstractmethod
    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        """Choose one communication decision."""


class NoCommunicationRequestPolicy(BaseRequestPolicy):
    """Never request a reply."""

    name = "no_communication"

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        del observation, rng
        return CommunicationDecision.no_request()


class FullCommunicationRequestPolicy(BaseRequestPolicy):
    """Receive both front and rear replies at every decision step."""

    name = "full_communication"

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        del observation, rng
        return CommunicationDecision.full_information()


class RandomRequestPolicy(BaseRequestPolicy):
    """Randomly request a front or rear reply at a configured rate."""

    name = "random_request"

    def __init__(self, request_probability: float = 1.0) -> None:
        if not 0.0 <= request_probability <= 1.0:
            raise ValueError("request_probability must be between zero and one")
        self.request_probability = float(request_probability)

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        del observation
        if float(rng.random()) >= self.request_probability:
            return CommunicationDecision.no_request()
        action = RequestAction.ASK_FRONT if int(rng.integers(2)) == 0 else RequestAction.ASK_REAR
        return CommunicationDecision.request(action)


class CyclicRequestPolicy(BaseRequestPolicy):
    """Cycle through no request, front, and rear for coverage collection."""

    name = "cyclic_request_coverage"

    def __init__(self) -> None:
        self._index = 0
        self._actions = (
            RequestAction.NO_REQUEST,
            RequestAction.ASK_FRONT,
            RequestAction.ASK_REAR,
        )

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        del observation, rng
        action = self._actions[self._index % len(self._actions)]
        self._index += 1
        return CommunicationDecision.request(action)


class PlanningValueRequestPolicy(BaseRequestPolicy):
    """Select the visible neighbor with the greatest analytic information value.

    The score is intentionally simple and interpretable.  It uses only the
    observable distance and relative speed for each target-lane slot.  A query
    is made only when at least one slot has a positive visible risk score.
    """

    name = "planning_value"

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        *,
        request_threshold: float = 0.0,
    ) -> None:
        self.config = config or EnvironmentConfig()
        if request_threshold < 0:
            raise ValueError("request_threshold must be non-negative")
        self.request_threshold = float(request_threshold)
        self._risk_request_active = False

    def value_scores(self, observation: np.ndarray) -> dict[RequestAction, float]:
        """Return front/rear risk scores used to choose a request."""

        local = LocalObservation.from_array(observation)
        gap = max(self.config.safe_gap_threshold, 1e-6)
        front_gap_risk = max(0.0, (gap - local.target_front_distance) / gap)
        rear_gap_risk = max(0.0, (gap - local.target_rear_distance) / gap)
        front_closing_risk = max(0.0, -local.target_front_relative_speed) / gap
        rear_closing_risk = max(0.0, local.target_rear_relative_speed) / gap
        return {
            RequestAction.ASK_FRONT: front_gap_risk + front_closing_risk,
            RequestAction.ASK_REAR: rear_gap_risk + rear_closing_risk,
        }

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        del rng
        scores = self.value_scores(observation)
        best_action = max(scores, key=scores.get)
        if scores[best_action] <= self.request_threshold:
            self._risk_request_active = False
            return CommunicationDecision.no_request()
        if self._risk_request_active:
            # One truthful reply remains the latest information for this
            # contiguous visible-risk episode. Repeating the same query every
            # step only spends cost without adding information.
            return CommunicationDecision.no_request()
        self._risk_request_active = True
        return CommunicationDecision.request(best_action)


class RLRequestPolicy(BaseRequestPolicy):
    """Adapter reserved for the Phase 14 learned request policy.

    A selector can be injected for experiments, but no learning or hidden-state
    access is implemented in Phases 10–11.  Keeping this boundary explicit
    prevents a future learner from silently changing the channel contract.
    """

    name = "rl_request_policy"

    def __init__(
        self,
        selector: Callable[[np.ndarray, np.random.Generator], CommunicationDecision] | None = None,
    ) -> None:
        self.selector = selector

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        if self.selector is None:
            raise NotImplementedError("RLRequestPolicy is reserved for Phase 14")
        decision = self.selector(np.asarray(observation, dtype=np.float32), rng)
        if not isinstance(decision, CommunicationDecision):
            raise TypeError("The RL request selector must return CommunicationDecision")
        return decision


# Short aliases keep the policy names readable in notebooks and evaluation code.
NoCommunicationPolicy = NoCommunicationRequestPolicy
FullCommunicationPolicy = FullCommunicationRequestPolicy

