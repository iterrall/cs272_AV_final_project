"""The request, planner, transition, and metric ordering for one decision step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from selective_communication.agents.interfaces import DrivingPlanner
from selective_communication.agents.request_policies import CommunicationDecision
from selective_communication.domain.actions import DrivingAction, RequestAction
from selective_communication.domain.metrics import EpisodeMetrics, StepMetrics
from selective_communication.environment.communication_channel import (
    CommunicationChannel,
    CommunicationResult,
)
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.reward_calculator import RewardCalculator


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """Full public result of one communication-and-driving decision window."""

    observation: np.ndarray
    next_observation: np.ndarray
    request: CommunicationResult
    driving_action: DrivingAction
    physical_reward: float
    driving_reward: float
    net_reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]
    metrics: StepMetrics


class DecisionCoordinator:
    """Compose a communication channel, planner, environment, and reward model."""

    def __init__(
        self,
        env: LaneChangeEnv,
        channel: CommunicationChannel,
        planner: DrivingPlanner,
        reward_calculator: RewardCalculator,
    ) -> None:
        self.env = env
        self.channel = channel
        self.planner = planner
        self.reward_calculator = reward_calculator
        self.episode_metrics = EpisodeMetrics()
        self._lane_change_completed_recorded = False
        self._safe_lane_change_recorded = False
        self._unsafe_lane_change_recorded = False

    def step(
        self,
        request_action: RequestAction | int | CommunicationDecision,
    ) -> DecisionResult:
        """Execute the required order and rerun the planner after the reply."""

        observation = np.asarray(self.env.observe(), dtype=np.float32).copy()
        self.channel.begin_decision_window()
        decision = (
            request_action
            if isinstance(request_action, CommunicationDecision)
            else CommunicationDecision.request(request_action)
        )
        request = (
            self.channel.request_all()
            if decision.full_communication
            else self.channel.request(decision.request_action)
        )
        if request.full_communication:
            plan_full = getattr(self.planner, "plan_full", None)
            if plan_full is None:
                raise TypeError(
                    "Full communication requires a planner.plan_full(observation, "
                    "responses) method; refusing to silently reduce two replies "
                    "to one message"
                )
            driving_action = plan_full(observation, request.responses)
        else:
            driving_action = self.planner.plan(observation, request.message)
        try:
            driving_action = DrivingAction(int(driving_action))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Planner produced an invalid driving action: {driving_action}"
            ) from error

        next_observation, physical_reward, terminated, truncated, info = self.env.step(
            driving_action
        )
        lane_change_completed = bool(info.get("lane_change_completed", False))
        new_lane_change_completion = bool(
            info.get(
                "lane_change_completed_event",
                lane_change_completed and not self._lane_change_completed_recorded,
            )
        )
        if new_lane_change_completion:
            self._lane_change_completed_recorded = True
        new_unsafe_lane_change = bool(
            info.get(
                "unsafe_lane_change_event",
                bool(info.get("unsafe_lane_change", False))
                and not self._unsafe_lane_change_recorded,
            )
        )
        if new_unsafe_lane_change:
            self._unsafe_lane_change_recorded = True
        new_safe_lane_change = bool(
            info.get(
                "safe_lane_change_event",
                new_lane_change_completion and bool(info["safe_lane_change"]),
            )
            and not new_unsafe_lane_change
        )

        # The environment reports whether the current state is safe/unsafe.
        # Reward bonuses and penalties are events, so pass one-time flags to
        # the calculator to avoid charging the same completed lane change on
        # every later timestep.
        reward_info = dict(info)
        reward_info["safe_lane_change"] = new_safe_lane_change
        reward_info["unsafe_lane_change"] = new_unsafe_lane_change
        reward_info["unsafe_lane_change_event"] = new_unsafe_lane_change
        breakdown = self.reward_calculator.calculate(
            progress_reward=physical_reward,
            info=reward_info,
            communication_cost=request.cost,
        )
        metrics = StepMetrics(
            collision=bool(info["collision"]),
            safe_lane_change=new_safe_lane_change,
            task_success=bool(info.get("task_success", new_safe_lane_change)),
            ttc_violation=bool(info["ttc_violation"]),
            gap_violation=bool(info["gap_violation"]),
            minimum_gap=float(info["minimum_gap"]),
            minimum_ttc=float(info["minimum_ttc"]),
            request_action=request.request_action,
            message=request.message,
            transmitted_bits=request.transmitted_bits,
            driving_reward=breakdown.driving_reward,
            communication_cost=breakdown.communication_cost,
            net_reward=breakdown.net_reward,
            requested_slots=request.requested_slots,
            full_communication=request.full_communication,
            deadline_failure=bool(info.get("deadline_failure", False)),
            merge_success=bool(info.get("merge_success", False)),
            unsafe_lane_change=new_unsafe_lane_change,
            safe_lane_change_event=new_safe_lane_change,
            unsafe_lane_change_event=new_unsafe_lane_change,
            lane_change_attempted=driving_action is DrivingAction.CHANGE_LANE,
            lane_change_completed=new_lane_change_completion,
        )
        public_info = dict(info)
        public_info.update(
            {
                "request_action": request.request_action,
                "message": request.message,
                "message_bits": request.message.encode(),
                "transmitted_bits": request.transmitted_bits,
                "communication_cost": request.cost,
                "requested_slots": request.requested_slots,
                "full_communication": request.full_communication,
                "responses": request.responses,
                "driving_reward": breakdown.driving_reward,
                "net_reward": breakdown.net_reward,
            }
        )
        self.episode_metrics.add(metrics)
        return DecisionResult(
            observation=observation,
            next_observation=np.asarray(next_observation, dtype=np.float32).copy(),
            request=request,
            driving_action=driving_action,
            physical_reward=float(physical_reward),
            driving_reward=breakdown.driving_reward,
            net_reward=breakdown.net_reward,
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=public_info,
            metrics=metrics,
        )
