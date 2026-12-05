"""Communication-aware episode and transition records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .actions import DrivingAction, RequestAction
from .enums import DistanceBin, GapTrend
from .messages import Message
from .metrics import EpisodeMetrics, StepMetrics


def _bool_array(
    values: np.ndarray | None,
    steps: int,
) -> np.ndarray:
    if values is None:
        return np.zeros(steps, dtype=bool)

    array = np.asarray(values, dtype=bool)

    if array.shape != (steps,):
        raise ValueError(
            f"Expected boolean array with shape ({steps},), "
            f"got {array.shape}"
        )

    return array


def _float_array(
    values: np.ndarray | None,
    steps: int,
    default: float,
) -> np.ndarray:
    if values is None:
        return np.full(
            steps,
            default,
            dtype=np.float32,
        )

    array = np.asarray(values, dtype=np.float32)

    if array.shape != (steps,):
        raise ValueError(
            f"Expected float array with shape ({steps},), "
            f"got {array.shape}"
        )

    return array


@dataclass(frozen=True, slots=True)
class DecisionTransition:
    """One communication-and-driving transition."""

    observation: np.ndarray
    request_action: int
    message_bits: np.ndarray
    driving_action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool
    physical_reward: float = 0.0
    driving_reward: float = 0.0
    communication_cost: float = 0.0
    transmitted_bits: int = 0
    response_message_bits: np.ndarray | None = None
    collision: bool = False
    safe_lane_change: bool = False
    ttc_violation: bool = False
    gap_violation: bool = False

    @property
    def net_reward(self) -> float:
        """Return the total reward after communication cost."""

        return float(self.reward)


@dataclass(slots=True)
class DecisionEpisodeTrajectory:
    """A contiguous episode of communication-and-driving transitions."""

    seed: int
    observations: np.ndarray
    request_actions: np.ndarray
    message_bits: np.ndarray
    driving_actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    physical_rewards: np.ndarray | None = None
    driving_rewards: np.ndarray | None = None
    communication_costs: np.ndarray | None = None
    transmitted_bits: np.ndarray | None = None
    response_message_bits: np.ndarray | None = None
    collision: np.ndarray | None = None
    safe_lane_change: np.ndarray | None = None
    task_success: np.ndarray | None = None
    ttc_violation: np.ndarray | None = None
    gap_violation: np.ndarray | None = None
    minimum_gap: np.ndarray | None = None
    minimum_ttc: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.observations = np.asarray(
            self.observations,
            dtype=np.float32,
        )
        self.request_actions = np.asarray(
            self.request_actions,
            dtype=np.int64,
        )
        self.message_bits = np.asarray(
            self.message_bits,
            dtype=np.uint8,
        )
        self.driving_actions = np.asarray(
            self.driving_actions,
            dtype=np.int64,
        )
        self.rewards = np.asarray(
            self.rewards,
            dtype=np.float32,
        )
        self.terminated = np.asarray(
            self.terminated,
            dtype=bool,
        )
        self.truncated = np.asarray(
            self.truncated,
            dtype=bool,
        )

        steps = len(self.request_actions)

        if (
            self.observations.ndim != 2
            or len(self.observations) != steps + 1
        ):
            raise ValueError(
                "observations must have shape "
                "(steps + 1, features)"
            )

        expected_message_shape = (
            steps,
            Message.ENCODED_WIDTH,
        )

        if self.message_bits.shape != expected_message_shape:
            raise ValueError(
                "message_bits must have shape "
                f"{expected_message_shape}"
            )

        if np.any(
            (self.message_bits != 0)
            & (self.message_bits != 1)
        ):
            raise ValueError(
                "message_bits must contain only zeroes and ones"
            )

        for name, values in (
            ("driving_actions", self.driving_actions),
            ("rewards", self.rewards),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
        ):
            if len(values) != steps:
                raise ValueError(
                    f"{name} must have one value per transition"
                )

        valid_request_actions = [
            int(action)
            for action in RequestAction
        ]

        if np.any(
            ~np.isin(
                self.request_actions,
                valid_request_actions,
            )
        ):
            raise ValueError(
                "request_actions contains an unknown "
                "RequestAction"
            )

        valid_driving_actions = [
            int(action)
            for action in DrivingAction
        ]

        if np.any(
            ~np.isin(
                self.driving_actions,
                valid_driving_actions,
            )
        ):
            raise ValueError(
                "driving_actions contains an unknown "
                "DrivingAction"
            )

        if not np.isfinite(self.observations).all():
            raise ValueError(
                "observations must contain only finite values"
            )

        self.physical_rewards = self._numeric_or_default(
            self.physical_rewards,
            steps,
            self.rewards,
        )

        self.driving_rewards = self._numeric_or_default(
            self.driving_rewards,
            steps,
            self.rewards,
        )

        self.communication_costs = _float_array(
            self.communication_costs,
            steps,
            0.0,
        )

        if self.transmitted_bits is None:
            self.transmitted_bits = np.asarray(
                [
                    (
                        0
                        if int(self.request_actions[index])
                        == int(RequestAction.NO_REQUEST)
                        else Message.decode(bits).bit_count
                    )
                    for index, bits in enumerate(
                        self.message_bits
                    )
                ],
                dtype=np.int64,
            )
        else:
            self.transmitted_bits = np.asarray(
                self.transmitted_bits,
                dtype=np.int64,
            )

            if self.transmitted_bits.shape != (steps,):
                raise ValueError(
                    "transmitted_bits must have one value "
                    "per transition"
                )

        if self.response_message_bits is None:
            unknown_bits = np.asarray(
                Message.unknown().encode(),
                dtype=np.uint8,
            )

            self.response_message_bits = np.broadcast_to(
                unknown_bits,
                (
                    steps,
                    2,
                    Message.ENCODED_WIDTH,
                ),
            ).copy()
        else:
            self.response_message_bits = np.asarray(
                self.response_message_bits,
                dtype=np.uint8,
            )

            expected_response_shape = (
                steps,
                2,
                Message.ENCODED_WIDTH,
            )

            if (
                self.response_message_bits.shape
                != expected_response_shape
            ):
                raise ValueError(
                    "response_message_bits must have shape "
                    f"{expected_response_shape}"
                )

            if np.any(
                (self.response_message_bits != 0)
                & (self.response_message_bits != 1)
            ):
                raise ValueError(
                    "response_message_bits must contain only "
                    "zeroes and ones"
                )

        self.collision = _bool_array(
            self.collision,
            steps,
        )
        self.safe_lane_change = _bool_array(
            self.safe_lane_change,
            steps,
        )
        self.task_success = _bool_array(
            self.task_success,
            steps,
        )
        self.ttc_violation = _bool_array(
            self.ttc_violation,
            steps,
        )
        self.gap_violation = _bool_array(
            self.gap_violation,
            steps,
        )

        self.minimum_gap = _float_array(
            self.minimum_gap,
            steps,
            float("inf"),
        )
        self.minimum_ttc = _float_array(
            self.minimum_ttc,
            steps,
            float("inf"),
        )

    @staticmethod
    def _numeric_or_default(
        values: np.ndarray | None,
        steps: int,
        default: np.ndarray,
    ) -> np.ndarray:
        if values is None:
            return np.asarray(
                default,
                dtype=np.float32,
            ).copy()

        array = np.asarray(
            values,
            dtype=np.float32,
        )

        if array.shape != (steps,):
            raise ValueError(
                f"Expected numeric array with shape ({steps},), "
                f"got {array.shape}"
            )

        return array

    @property
    def num_steps(self) -> int:
        return int(len(self.request_actions))

    @property
    def transitions(self) -> tuple[DecisionTransition, ...]:
        """Return transition views without hidden-state fields."""

        return tuple(
            DecisionTransition(
                observation=self.observations[index],
                request_action=int(
                    self.request_actions[index]
                ),
                message_bits=self.message_bits[index],
                driving_action=int(
                    self.driving_actions[index]
                ),
                reward=float(
                    self.rewards[index]
                ),
                next_observation=self.observations[
                    index + 1
                ],
                terminated=bool(
                    self.terminated[index]
                ),
                truncated=bool(
                    self.truncated[index]
                ),
                physical_reward=float(
                    self.physical_rewards[index]
                ),
                driving_reward=float(
                    self.driving_rewards[index]
                ),
                communication_cost=float(
                    self.communication_costs[index]
                ),
                transmitted_bits=int(
                    self.transmitted_bits[index]
                ),
                response_message_bits=(
                    self.response_message_bits[index].copy()
                ),
                collision=bool(
                    self.collision[index]
                ),
                safe_lane_change=bool(
                    self.safe_lane_change[index]
                ),
                ttc_violation=bool(
                    self.ttc_violation[index]
                ),
                gap_violation=bool(
                    self.gap_violation[index]
                ),
            )
            for index in range(self.num_steps)
        )

    def episode_metrics(self) -> EpisodeMetrics:
        """Reconstruct aggregate metrics."""

        metrics = EpisodeMetrics()

        for index, message_bits in enumerate(
            self.message_bits
        ):
            message = Message.decode(message_bits)
            request_action = RequestAction(
                int(self.request_actions[index])
            )

            metrics.add(
                StepMetrics(
                    collision=bool(
                        self.collision[index]
                    ),
                    safe_lane_change=bool(
                        self.safe_lane_change[index]
                    ),
                    task_success=bool(
                        self.task_success[index]
                    ),
                    ttc_violation=bool(
                        self.ttc_violation[index]
                    ),
                    gap_violation=bool(
                        self.gap_violation[index]
                    ),
                    minimum_gap=float(
                        self.minimum_gap[index]
                    ),
                    minimum_ttc=float(
                        self.minimum_ttc[index]
                    ),
                    request_action=request_action,
                    message=message,
                    transmitted_bits=int(
                        self.transmitted_bits[index]
                    ),
                    driving_reward=float(
                        self.driving_rewards[index]
                    ),
                    communication_cost=float(
                        self.communication_costs[index]
                    ),
                    net_reward=float(
                        self.rewards[index]
                    ),
                    requested_slots=(
                        int(
                            self.metadata.get(
                                "full_communication_slots",
                                2,
                            )
                        )
                        if bool(
                            self.metadata.get(
                                "full_communication",
                                False,
                            )
                        )
                        else int(
                            request_action
                            is not RequestAction.NO_REQUEST
                        )
                    ),
                    full_communication=bool(
                        self.metadata.get(
                            "full_communication",
                            False,
                        )
                    ),
                )
            )

        return metrics

    def save(self, path: str | Path) -> Path:
        """Save this episode as a compressed NumPy archive."""

        destination = Path(path)
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.savez_compressed(
            destination,
            seed=np.asarray(
                self.seed,
                dtype=np.int64,
            ),
            observations=self.observations,
            request_actions=self.request_actions,
            message_bits=self.message_bits,
            driving_actions=self.driving_actions,
            rewards=self.rewards,
            physical_rewards=self.physical_rewards,
            driving_rewards=self.driving_rewards,
            communication_costs=self.communication_costs,
            transmitted_bits=self.transmitted_bits,
            response_message_bits=(
                self.response_message_bits
            ),
            collision=self.collision,
            safe_lane_change=self.safe_lane_change,
            task_success=self.task_success,
            ttc_violation=self.ttc_violation,
            gap_violation=self.gap_violation,
            minimum_gap=self.minimum_gap,
            minimum_ttc=self.minimum_ttc,
            terminated=self.terminated,
            truncated=self.truncated,
            metadata_json=np.asarray(
                json.dumps(
                    self.metadata,
                    default=str,
                )
            ),
        )

        return destination

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> DecisionEpisodeTrajectory:
        """Load an episode saved by :meth:`save`."""

        with np.load(
            path,
            allow_pickle=False,
        ) as data:
            metadata = json.loads(
                str(data["metadata_json"].item())
            )

            return cls(
                seed=int(data["seed"].item()),
                observations=data["observations"],
                request_actions=data[
                    "request_actions"
                ],
                message_bits=data["message_bits"],
                driving_actions=data[
                    "driving_actions"
                ],
                rewards=data["rewards"],
                physical_rewards=data[
                    "physical_rewards"
                ],
                driving_rewards=data[
                    "driving_rewards"
                ],
                communication_costs=data[
                    "communication_costs"
                ],
                transmitted_bits=data[
                    "transmitted_bits"
                ],
                response_message_bits=(
                    data["response_message_bits"]
                    if "response_message_bits"
                    in data.files
                    else None
                ),
                collision=data["collision"],
                safe_lane_change=data[
                    "safe_lane_change"
                ],
                task_success=data[
                    "task_success"
                ],
                ttc_violation=data[
                    "ttc_violation"
                ],
                gap_violation=data[
                    "gap_violation"
                ],
                minimum_gap=data[
                    "minimum_gap"
                ],
                minimum_ttc=data[
                    "minimum_ttc"
                ],
                terminated=data[
                    "terminated"
                ],
                truncated=data[
                    "truncated"
                ],
                metadata=metadata,
            )


def make_unknown_message_bits() -> np.ndarray:
    """Return the policy input for no communication."""

    return np.asarray(
        Message.unknown().encode(),
        dtype=np.uint8,
    )


def make_known_no_conflict_bits() -> np.ndarray:
    """Return a known negative reply for fixtures."""

    return np.asarray(
        Message.no_conflict(
            DistanceBin.FAR,
            GapTrend.STABLE,
        ).encode(),
        dtype=np.uint8,
    )