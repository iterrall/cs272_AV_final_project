"""Unit tests for reward arithmetic and episode metric aggregation."""

import pytest

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import RequestAction
from selective_communication.domain.enums import DistanceBin, GapTrend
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

    assert breakdown.progress_reward == 0.8
    assert breakdown.driving_reward == pytest.approx(-0.55)
    assert breakdown.net_reward == pytest.approx(-0.6)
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
