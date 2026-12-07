"""Unit tests for reward arithmetic and episode metric aggregation."""

import numpy as np
import pytest

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import RequestAction
from selective_communication.domain.enums import DistanceBin, GapTrend
from selective_communication.domain.experience import DecisionEpisodeTrajectory
from selective_communication.domain.messages import Message
from selective_communication.domain.metrics import EpisodeMetrics, StepMetrics
from selective_communication.environment.reward_calculator import RewardCalculator


def test_reward_calculator_keeps_components_and_cost_separate() -> None:
    config = EnvironmentConfig(
        lane_change_success_reward=1.0,
        collision_penalty=2.0,
        ttc_violation_penalty=0.25,
        gap_violation_penalty=0.1,
    )
    breakdown = RewardCalculator(config).calculate(
        progress_reward=0.8,
        info={
            "safe_lane_change": True,
            "collision": True,
            "ttc_violation": True,
            "gap_violation": True,
        },
        communication_cost=0.05,
    )

    assert breakdown.progress_reward == pytest.approx(0.08)
    assert breakdown.driving_reward == pytest.approx(-1.27)
    assert breakdown.net_reward == pytest.approx(-1.32)
    assert breakdown.communication_cost == 0.05


def test_episode_metrics_aggregate_requests_bits_and_safety_separately() -> None:
    message = Message.no_conflict(DistanceBin.FAR, GapTrend.STABLE)
    step = StepMetrics(
        collision=False,
        safe_lane_change=True,
        task_success=True,
        ttc_violation=False,
        gap_violation=False,
        minimum_gap=20.0,
        minimum_ttc=float("inf"),
        request_action=RequestAction.ASK_FRONT,
        message=message,
        transmitted_bits=message.bit_count,
        driving_reward=1.0,
        communication_cost=0.05,
        net_reward=0.95,
    )
    metrics = EpisodeMetrics()
    metrics.add(step)
    metrics.add(step)

    assert metrics.steps == 2
    assert metrics.request_count == 2
    assert metrics.transmitted_bits == 12
    assert metrics.task_success
    assert metrics.net_reward == 1.9


def test_collision_after_lane_change_invalidates_episode_task_success() -> None:
    message = Message.no_conflict(DistanceBin.FAR, GapTrend.STABLE)
    completed_lane_change = StepMetrics(
        collision=False,
        safe_lane_change=True,
        task_success=True,
        ttc_violation=False,
        gap_violation=False,
        minimum_gap=20.0,
        minimum_ttc=float("inf"),
        request_action=RequestAction.NO_REQUEST,
        message=message,
        transmitted_bits=0,
        driving_reward=1.0,
        communication_cost=0.0,
        net_reward=1.0,
        safe_lane_change_event=True,
        lane_change_completed=True,
    )
    later_collision = StepMetrics(
        collision=True,
        safe_lane_change=True,
        task_success=True,
        ttc_violation=False,
        gap_violation=False,
        minimum_gap=0.0,
        minimum_ttc=0.0,
        request_action=RequestAction.NO_REQUEST,
        message=message,
        transmitted_bits=0,
        driving_reward=-1.0,
        communication_cost=0.0,
        net_reward=-1.0,
        safe_lane_change_event=False,
        lane_change_completed=False,
    )

    metrics = EpisodeMetrics()
    metrics.add(completed_lane_change)
    assert metrics.task_success
    metrics.add(later_collision)

    assert metrics.collision_count == 1
    assert metrics.safe_lane_change_count == 1
    assert not metrics.task_success


def test_deadline_failure_invalidates_task_success_without_collision() -> None:
    message = Message.no_conflict(DistanceBin.FAR, GapTrend.STABLE)
    step = StepMetrics(
        collision=False,
        safe_lane_change=False,
        task_success=False,
        ttc_violation=False,
        gap_violation=False,
        minimum_gap=20.0,
        minimum_ttc=float("inf"),
        request_action=RequestAction.NO_REQUEST,
        message=message,
        transmitted_bits=0,
        driving_reward=-3.0,
        communication_cost=0.0,
        net_reward=-3.0,
        deadline_failure=True,
    )

    metrics = EpisodeMetrics()
    metrics.add(step)

    assert metrics.deadline_failure_count == 1
    assert metrics.collision_count == 0
    assert metrics.merge_success_count == 0
    assert not metrics.task_success


def test_collision_does_not_also_count_as_deadline_failure() -> None:
    message = Message.no_conflict(DistanceBin.FAR, GapTrend.STABLE)
    step = StepMetrics(
        collision=True,
        safe_lane_change=False,
        task_success=False,
        ttc_violation=False,
        gap_violation=True,
        minimum_gap=0.0,
        minimum_ttc=0.0,
        request_action=RequestAction.NO_REQUEST,
        message=message,
        transmitted_bits=0,
        driving_reward=-2.0,
        communication_cost=0.0,
        net_reward=-2.0,
        deadline_failure=True,
    )

    metrics = EpisodeMetrics()
    metrics.add(step)

    assert metrics.collision_count == 1
    assert metrics.deadline_failure_count == 0
    assert not metrics.task_success


def test_reward_does_not_double_charge_collision_and_deadline_failure() -> None:
    config = EnvironmentConfig()
    breakdown = RewardCalculator(config).calculate(
        progress_reward=0.0,
        info={
            "collision": True,
            "deadline_failure": True,
            "merge_success": False,
            "safe_lane_change": False,
            "ttc_violation": False,
            "gap_violation": False,
        },
        communication_cost=0.0,
    )

    assert breakdown.collision_penalty == config.collision_penalty
    assert breakdown.deadline_failure_penalty == 0.0


def test_persistent_lane_change_states_do_not_create_new_events() -> None:
    message = Message.unknown()
    first = StepMetrics(
        collision=False,
        safe_lane_change=False,
        task_success=False,
        ttc_violation=False,
        gap_violation=True,
        minimum_gap=3.0,
        minimum_ttc=1.0,
        request_action=RequestAction.NO_REQUEST,
        message=message,
        transmitted_bits=0,
        driving_reward=0.0,
        communication_cost=0.0,
        net_reward=0.0,
        unsafe_lane_change=True,
        unsafe_lane_change_event=True,
        lane_change_completed=True,
    )
    persistent = StepMetrics(
        collision=False,
        safe_lane_change=False,
        task_success=False,
        ttc_violation=False,
        gap_violation=True,
        minimum_gap=3.0,
        minimum_ttc=1.0,
        request_action=RequestAction.NO_REQUEST,
        message=message,
        transmitted_bits=0,
        driving_reward=0.0,
        communication_cost=0.0,
        net_reward=0.0,
        unsafe_lane_change=True,
        unsafe_lane_change_event=False,
        lane_change_completed=False,
    )
    metrics = EpisodeMetrics()
    metrics.add(first)
    metrics.add(persistent)

    assert metrics.unsafe_lane_change_count == 1

    config = EnvironmentConfig()
    first_reward = RewardCalculator(config).calculate(
        progress_reward=0.0,
        info={"unsafe_lane_change_event": True},
        communication_cost=0.0,
    )
    later_reward = RewardCalculator(config).calculate(
        progress_reward=0.0,
        info={"unsafe_lane_change": True, "unsafe_lane_change_event": False},
        communication_cost=0.0,
    )
    assert first_reward.unsafe_lane_change_penalty == config.unsafe_lane_change_penalty
    assert later_reward.unsafe_lane_change_penalty == 0.0


def test_trajectory_reconstruction_preserves_lane_change_events(tmp_path) -> None:
    steps = 2
    unknown = np.asarray(Message.unknown().encode(), dtype=np.uint8)
    trajectory = DecisionEpisodeTrajectory(
        seed=7,
        observations=np.zeros((steps + 1, 8), dtype=np.float32),
        request_actions=np.zeros(steps, dtype=np.int64),
        message_bits=np.broadcast_to(unknown, (steps, unknown.size)).copy(),
        driving_actions=np.asarray([3, 0], dtype=np.int64),
        rewards=np.zeros(steps, dtype=np.float32),
        terminated=np.zeros(steps, dtype=bool),
        truncated=np.zeros(steps, dtype=bool),
        collision=np.zeros(steps, dtype=bool),
        safe_lane_change=np.ones(steps, dtype=bool),
        task_success=np.ones(steps, dtype=bool),
        ttc_violation=np.zeros(steps, dtype=bool),
        gap_violation=np.zeros(steps, dtype=bool),
        deadline_failure=np.zeros(steps, dtype=bool),
        merge_success=np.ones(steps, dtype=bool),
        unsafe_lane_change=np.zeros(steps, dtype=bool),
        lane_change_completed=np.asarray([True, False]),
        safe_lane_change_event=np.asarray([True, False]),
        unsafe_lane_change_event=np.zeros(steps, dtype=bool),
    )

    metrics = trajectory.episode_metrics()
    assert metrics.safe_lane_change_count == 1
    assert metrics.unsafe_lane_change_count == 0
    assert metrics.lane_change_completed_count == 1

    restored = DecisionEpisodeTrajectory.load(trajectory.save(tmp_path / "episode.npz"))
    restored_metrics = restored.episode_metrics()
    assert restored_metrics.safe_lane_change_count == 1
    assert restored_metrics.lane_change_completed_count == 1
