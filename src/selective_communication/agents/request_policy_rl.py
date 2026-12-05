"""A small PPO request policy for Phase 13.

The learner is intentionally narrow: it selects one communication action from
``LocalObservation`` only.  It does not own an environment, scenario layout,
hidden state, or neighbor behavior.  Those concerns stay in the environment
and ``CommunicationChannel`` dependencies used by the trainer.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from selective_communication.agents.driving import HeuristicDrivingPlanner
from selective_communication.agents.request_policies import (
    BaseRequestPolicy,
    CommunicationDecision,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.data.collection import DrivingPlannerFactory
from selective_communication.domain.actions import RequestAction
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.reward_calculator import RewardCalculator
from selective_communication.environment.scenario_generator import ScenarioRequest


@dataclass(frozen=True, slots=True)
class PPORequestPolicyConfig:
    """PPO and network settings for a reproducible small request learner."""

    observation_dim: int = 8
    hidden_dim: int = 64
    action_count: int = 3
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_gradient_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 64
    updates: int = 10
    episodes_per_update: int = 8
    seed: int = 0
    device: str = "cpu"
    checkpoint_dir: str = "outputs/phase13/request_policy"

    def __post_init__(self) -> None:
        if self.observation_dim <= 0 or self.hidden_dim <= 0 or self.action_count != 3:
            raise ValueError("PPO dimensions must be positive and action_count must be three")
        if self.learning_rate <= 0 or not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("invalid PPO learning-rate or discount settings")
        if not 0 < self.clip_epsilon <= 1:
            raise ValueError("clip_epsilon must be in (0, 1]")
        if self.entropy_coefficient < 0 or self.value_coefficient < 0:
            raise ValueError("PPO loss coefficients must be non-negative")
        if self.max_gradient_norm < 0 or self.update_epochs <= 0 or self.minibatch_size <= 0:
            raise ValueError("invalid PPO optimization settings")
        if self.updates <= 0 or self.episodes_per_update <= 0:
            raise ValueError("updates and episodes_per_update must be positive")
        if self.device not in {"cpu", "cuda", "mps", "auto"}:
            raise ValueError("device must be cpu, cuda, mps, or auto")

    def to_mapping(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> PPORequestPolicyConfig:
        return cls(**dict(values))


class RequestPolicyNetwork(nn.Module):
    """Actor-critic network whose only input is the eight-value local vector."""

    def __init__(self, observation_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.observation_dim = observation_dim
        self.backbone = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_dim, 3)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        if observation.ndim == 1:
            observation = observation.unsqueeze(0)
        if observation.ndim != 2 or observation.shape[-1] != self.observation_dim:
            raise ValueError(
                f"observation must have shape (batch, {self.observation_dim})"
            )
        features = self.backbone(observation.float())
        return self.policy_head(features), self.value_head(features).squeeze(-1)


class PPORequestPolicy(BaseRequestPolicy):
    """Three-action PPO actor used by the communication decision layer."""

    name = "ppo_request_policy"

    def __init__(self, config: PPORequestPolicyConfig | None = None) -> None:
        self.config = config or PPORequestPolicyConfig()
        self.device = resolve_device(self.config.device)
        set_request_policy_seed(self.config.seed)
        self.network = RequestPolicyNetwork(
            observation_dim=self.config.observation_dim,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        # Sampling on CPU with a private generator keeps repeated evaluation
        # independent of unrelated NumPy or simulator random-number calls.
        self._sample_generator = torch.Generator(device="cpu")
        self._sample_generator.manual_seed(self.config.seed)

    def _distribution(self, observation: np.ndarray | Tensor) -> tuple[Categorical, Tensor]:
        values = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        logits, value = self.network(values)
        return Categorical(logits=logits), value

    def act(
        self,
        observation: np.ndarray | Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        """Return ``(request_action, log_probability, value)``."""

        with torch.no_grad():
            distribution, value = self._distribution(observation)
            if deterministic:
                action = torch.argmax(distribution.logits, dim=-1)
            else:
                probabilities = distribution.probs.detach().cpu()
                action = torch.multinomial(
                    probabilities,
                    num_samples=1,
                    generator=self._sample_generator,
                ).squeeze(-1)
            action_value = int(action[0].item())
            log_probability = float(distribution.log_prob(action.to(self.device))[0].item())
            return action_value, log_probability, float(value[0].item())

    def select_request(
        self,
        observation: np.ndarray,
        rng: np.random.Generator,
    ) -> CommunicationDecision:
        """Select a request from local observation; ``rng`` is not hidden input."""

        del rng
        action, _, _ = self.act(np.asarray(observation, dtype=np.float32))
        return CommunicationDecision.request(RequestAction(action))

    def evaluate_actions(
        self,
        observations: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        distribution, values = self._distribution(observations)
        return distribution.log_prob(actions), distribution.entropy(), values


@dataclass(frozen=True, slots=True)
class PPOTrainingResult:
    """Saved PPO training summary."""

    checkpoint: Path
    history: tuple[dict[str, float], ...]
    device: str


@dataclass(frozen=True, slots=True)
class _Transition:
    observation: np.ndarray
    action: int
    log_probability: float
    value: float
    reward: float
    done: bool


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def set_request_policy_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PPORequestPolicyTrainer:
    """Collect on-policy requests and optimize only the request network."""

    def __init__(
        self,
        policy: PPORequestPolicy,
        environment_config: EnvironmentConfig,
        *,
        driving_planner_factory: DrivingPlannerFactory | None = None,
        world_model: nn.Module | None = None,
    ) -> None:
        self.policy = policy
        self.config = policy.config
        self.environment_config = environment_config
        self.driving_planner_factory = driving_planner_factory or (
            lambda seed: HeuristicDrivingPlanner()
        )
        self.world_model = world_model
        if self.world_model is not None:
            self.world_model.eval()
            for parameter in self.world_model.parameters():
                parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.policy.network.parameters(), lr=self.config.learning_rate
        )
        self.rng = np.random.default_rng(self.config.seed)
        self.history: list[dict[str, float]] = []

    def _collect_episode(
        self,
        seed: int,
        scenario_request: ScenarioRequest | None,
        max_steps: int | None,
    ) -> tuple[list[_Transition], float, int, float, float, int]:
        env = LaneChangeEnv(self.environment_config, scenario_request=scenario_request)
        transitions: list[_Transition] = []
        episode_return = 0.0
        driving_return = 0.0
        communication_cost = 0.0
        collision_count = 0
        request_count = 0
        try:
            observation, _ = env.reset(seed=seed)
            planner = self.driving_planner_factory(seed)
            coordinator = DecisionCoordinator(
                env=env,
                channel=env.create_communication_channel(),
                planner=planner,
                reward_calculator=RewardCalculator(self.environment_config),
            )
            for _ in range(max_steps or 10_000):
                action, log_probability, value = self.policy.act(observation)
                result = coordinator.step(CommunicationDecision.request(action))
                done = bool(result.terminated or result.truncated)
                transitions.append(
                    _Transition(
                        observation=np.asarray(observation, dtype=np.float32).copy(),
                        action=action,
                        log_probability=log_probability,
                        value=value,
                        reward=float(result.net_reward),
                        done=done,
                    )
                )
                episode_return += float(result.net_reward)
                driving_return += float(result.driving_reward)
                communication_cost += float(result.request.cost)
                collision_count += int(result.metrics.collision)
                request_count += int(result.request.request_action is not RequestAction.NO_REQUEST)
                observation = result.next_observation
                if done:
                    break
            if transitions and not transitions[-1].done:
                # A caller-imposed horizon is an episode boundary for PPO's
                # small acceptance runs; no hidden state is needed to mark it.
                last = transitions[-1]
                transitions[-1] = _Transition(
                    last.observation,
                    last.action,
                    last.log_probability,
                    last.value,
                    last.reward,
                    True,
                )
        finally:
            env.close()
        return (
            transitions,
            episode_return,
            request_count,
            driving_return,
            communication_cost,
            collision_count,
        )

    def _advantages(
        self,
        transitions: Sequence[_Transition],
    ) -> tuple[np.ndarray, np.ndarray]:
        rewards = np.asarray([item.reward for item in transitions], dtype=np.float32)
        values = np.asarray([item.value for item in transitions], dtype=np.float32)
        dones = np.asarray([item.done for item in transitions], dtype=np.float32)
        advantages = np.zeros_like(rewards)
        running = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            next_value = values[index + 1] if index + 1 < len(values) else 0.0
            delta = (
                rewards[index]
                + self.config.gamma * next_value * (1 - dones[index])
                - values[index]
            )
            running = (
                delta
                + self.config.gamma
                * self.config.gae_lambda
                * (1 - dones[index])
                * running
            )
            advantages[index] = running
        return advantages, advantages + values

    def _update(self, transitions: Sequence[_Transition]) -> dict[str, float]:
        observations = torch.as_tensor(
            np.stack([item.observation for item in transitions]),
            device=self.policy.device,
            dtype=torch.float32,
        )
        actions = torch.as_tensor(
            [item.action for item in transitions], device=self.policy.device, dtype=torch.long
        )
        old_log_probabilities = torch.as_tensor(
            [item.log_probability for item in transitions],
            device=self.policy.device,
            dtype=torch.float32,
        )
        advantages, returns = self._advantages(transitions)
        advantage_tensor = torch.as_tensor(
            advantages, device=self.policy.device, dtype=torch.float32
        )
        return_tensor = torch.as_tensor(returns, device=self.policy.device, dtype=torch.float32)
        advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (
            advantage_tensor.std(unbiased=False) + 1e-8
        )

        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "updates": 0.0}
        for _ in range(self.config.update_epochs):
            order = self.rng.permutation(len(transitions))
            for start in range(0, len(order), self.config.minibatch_size):
                indices = torch.as_tensor(
                    order[start : start + self.config.minibatch_size],
                    device=self.policy.device,
                    dtype=torch.long,
                )
                log_probabilities, entropy, values = self.policy.evaluate_actions(
                    observations[indices], actions[indices]
                )
                ratio = torch.exp(log_probabilities - old_log_probabilities[indices])
                unclipped = ratio * advantage_tensor[indices]
                clipped = torch.clamp(
                    ratio,
                    1 - self.config.clip_epsilon,
                    1 + self.config.clip_epsilon,
                ) * advantage_tensor[indices]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = torch.mean((values - return_tensor[indices]) ** 2)
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy_mean
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.config.max_gradient_norm > 0:
                    nn.utils.clip_grad_norm_(
                        self.policy.network.parameters(), self.config.max_gradient_norm
                    )
                self.optimizer.step()
                totals["policy_loss"] += float(policy_loss.item())
                totals["value_loss"] += float(value_loss.item())
                totals["entropy"] += float(entropy_mean.item())
                totals["updates"] += 1.0
        divisor = max(totals.pop("updates"), 1.0)
        return {key: value / divisor for key, value in totals.items()}

    def fit(
        self,
        *,
        seeds: Sequence[int],
        scenario_requests: Sequence[ScenarioRequest | None] | None = None,
        max_steps: int | None = None,
    ) -> PPOTrainingResult:
        """Train for the configured updates and save a metadata-rich checkpoint."""

        if not seeds:
            raise ValueError("At least one seed is required")
        if scenario_requests is not None and len(scenario_requests) != len(seeds):
            raise ValueError("scenario_requests must align with seeds")
        set_request_policy_seed(self.config.seed)
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / "request_policy_best.pt"
        best_return = -float("inf")
        for update in range(1, self.config.updates + 1):
            transitions: list[_Transition] = []
            returns: list[float] = []
            driving_returns: list[float] = []
            communication_costs: list[float] = []
            collisions: list[int] = []
            requests = 0
            for episode_index in range(self.config.episodes_per_update):
                seed_index = (
                    (update - 1) * self.config.episodes_per_update + episode_index
                ) % len(seeds)
                seed = int(seeds[seed_index])
                scenario_request = (
                    scenario_requests[episode_index % len(scenario_requests)]
                    if scenario_requests is not None
                    else None
                )
                (
                    episode_transitions,
                    episode_return,
                    episode_requests,
                    episode_driving_return,
                    episode_communication_cost,
                    episode_collisions,
                ) = self._collect_episode(seed, scenario_request, max_steps)
                transitions.extend(episode_transitions)
                returns.append(episode_return)
                driving_returns.append(episode_driving_return)
                communication_costs.append(episode_communication_cost)
                collisions.append(episode_collisions)
                requests += episode_requests
            if not transitions:
                raise RuntimeError("PPO collection produced no transitions")
            losses = self._update(transitions)
            record = {
                "update": float(update),
                "mean_return": float(np.mean(returns)),
                "mean_driving_reward": float(np.mean(driving_returns)),
                "mean_communication_cost": float(np.mean(communication_costs)),
                "collision_rate": float(np.mean(np.asarray(collisions) > 0)),
                "mean_requests": float(requests / len(returns)),
                "steps": float(len(transitions)),
                **losses,
            }
            if not all(np.isfinite(value) for value in record.values()):
                raise FloatingPointError("PPO training produced a non-finite metric")
            self.history.append(record)
            if record["mean_return"] >= best_return:
                best_return = record["mean_return"]
                save_request_policy_checkpoint(
                    checkpoint_path,
                    self.policy,
                    self.optimizer,
                    self.history,
                    world_model_frozen=self.world_model is not None,
                )
        return PPOTrainingResult(checkpoint_path, tuple(self.history), str(self.policy.device))


def save_request_policy_checkpoint(
    path: str | Path,
    policy: PPORequestPolicy,
    optimizer: torch.optim.Optimizer | None = None,
    history: Sequence[dict[str, float]] = (),
    *,
    world_model_frozen: bool = True,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "selective_communication_ppo_request_policy_v1",
        "config": policy.config.to_mapping(),
        "network": policy.network.state_dict(),
        "history": list(history),
        "world_model_frozen": bool(world_model_frozen),
        "request_actions": [action.name for action in RequestAction],
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, destination)
    (destination.with_suffix(".json")).write_text(
        json.dumps(
            {
                "schema": payload["schema"],
                "config": payload["config"],
                "history": payload["history"],
                "world_model_frozen": payload["world_model_frozen"],
                "request_actions": payload["request_actions"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def load_request_policy_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[PPORequestPolicy, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("schema") != "selective_communication_ppo_request_policy_v1":
        raise ValueError("Unsupported request-policy checkpoint schema")
    config_values = dict(payload["config"])
    if isinstance(map_location, torch.device):
        config_values["device"] = map_location.type
    elif isinstance(map_location, str) and map_location in {"cpu", "cuda", "mps"}:
        config_values["device"] = map_location
    config = PPORequestPolicyConfig.from_mapping(config_values)
    policy = PPORequestPolicy(config)
    policy.network.load_state_dict(payload["network"])
    return policy, payload


def train_request_policy(
    environment_config: EnvironmentConfig,
    *,
    policy_config: PPORequestPolicyConfig | None = None,
    seeds: Sequence[int] = tuple(range(8)),
    scenario_requests: Sequence[ScenarioRequest | None] | None = None,
    max_steps: int | None = 5,
    driving_planner_factory: DrivingPlannerFactory | None = None,
    world_model: nn.Module | None = None,
) -> PPOTrainingResult:
    """Convenience entry point for a small PPO request-policy experiment."""

    policy = PPORequestPolicy(policy_config)
    trainer = PPORequestPolicyTrainer(
        policy,
        environment_config,
        driving_planner_factory=driving_planner_factory,
        world_model=world_model,
    )
    return trainer.fit(
        seeds=seeds,
        scenario_requests=scenario_requests,
        max_steps=max_steps,
    )
