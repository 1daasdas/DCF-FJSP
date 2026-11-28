"""Complete-episode PPO optimization for the clean DCF model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from .model import DCFModel
from .runtime import DCFEnvironment, DCFObservation, flat_actions_to_environment, model_forward


@dataclass(frozen=True)
class PPOSettings:
    """PPO values reported for the DCF training setup."""

    learning_rate: float
    adam_betas: tuple[float, float]
    discount_factor: float
    clip_ratio: float
    policy_loss_coefficient: float
    value_loss_coefficient: float
    entropy_coefficient: float
    update_epochs: int
    minibatch_size: int


@dataclass(frozen=True)
class PPOStatistics:
    policy_loss: float
    value_loss: float
    entropy: float
    mean_reward: float


@dataclass
class _Episode:
    observations: list[DCFObservation]
    actions: list[torch.Tensor]
    log_probabilities: list[torch.Tensor]
    rewards: list[torch.Tensor]
    terminals: list[torch.Tensor]


class PPOTrainer:
    """Collect a complete parallel episode and perform one PPO update."""

    def __init__(self, model: DCFModel, settings: PPOSettings) -> None:
        self.model = model
        self.settings = settings
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=settings.learning_rate, betas=settings.adam_betas
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def collect(self, environment: DCFEnvironment) -> _Episode:
        observation = environment.reset().to(self.device)
        episode = _Episode([], [], [], [], [])
        while True:
            output = model_forward(self.model, observation)
            distribution = Categorical(probs=output.action_probabilities)
            flat_actions = distribution.sample()
            actions = flat_actions_to_environment(flat_actions, observation.current_operations)
            next_observation, rewards, terminals, _ = environment.step(actions)
            episode.observations.append(observation.detach())
            episode.actions.append(flat_actions.detach())
            episode.log_probabilities.append(distribution.log_prob(flat_actions).detach())
            episode.rewards.append(rewards.to(self.device).detach())
            episode.terminals.append(terminals.to(self.device).bool().detach())
            if bool(terminals.all()):
                break
            observation = next_observation.to(self.device)
        return episode

    def _discounted_returns(self, episode: _Episode) -> torch.Tensor:
        running = torch.zeros_like(episode.rewards[-1])
        returns: list[torch.Tensor] = []
        for rewards, terminals in reversed(list(zip(episode.rewards, episode.terminals))):
            running = rewards + self.settings.discount_factor * running * (~terminals)
            returns.append(running)
        returns.reverse()
        values = torch.stack(returns, dim=0)
        mean = values.mean(dim=0, keepdim=True)
        std = values.std(dim=0, keepdim=True, unbiased=values.size(0) > 1)
        return ((values - mean) / (std + 1e-5)).flatten()

    def update(self, episode: _Episode) -> PPOStatistics:
        observations = DCFObservation.concatenate(episode.observations)
        actions = torch.cat(episode.actions, dim=0)
        old_log_probabilities = torch.cat(episode.log_probabilities, dim=0)
        returns = self._discounted_returns(episode)
        sample_count = actions.size(0)
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        self.model.train()

        for _ in range(self.settings.update_epochs):
            for start in range(0, sample_count, self.settings.minibatch_size):
                stop = min(start + self.settings.minibatch_size, sample_count)
                indexes = torch.arange(start, stop, device=self.device)
                output = model_forward(self.model, observations.index_select(indexes))
                distribution = Categorical(probs=output.action_probabilities)
                log_probabilities = distribution.log_prob(actions[indexes])
                ratios = torch.exp(log_probabilities - old_log_probabilities[indexes])
                advantages = returns[indexes] - output.state_values.detach()
                unclipped = ratios * advantages
                clipped = torch.clamp(
                    ratios, 1.0 - self.settings.clip_ratio, 1.0 + self.settings.clip_ratio
                ) * advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(output.state_values, returns[indexes])
                entropy = distribution.entropy().mean()
                loss = (
                    self.settings.policy_loss_coefficient * policy_loss
                    + self.settings.value_loss_coefficient * value_loss
                    - self.settings.entropy_coefficient * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                entropies.append(float(entropy.detach()))

        def average(values: list[float]) -> float:
            return sum(values) / max(len(values), 1)

        total_rewards = torch.stack(episode.rewards, dim=0).sum(dim=0)
        return PPOStatistics(
            policy_loss=average(policy_losses),
            value_loss=average(value_losses),
            entropy=average(entropies),
            mean_reward=float(total_rewards.mean()),
        )

    def train_update(self, environment: DCFEnvironment) -> PPOStatistics:
        self.model.train()
        return self.update(self.collect(environment))
