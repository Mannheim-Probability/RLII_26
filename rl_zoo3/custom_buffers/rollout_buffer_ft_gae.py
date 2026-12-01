from typing import Union

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.buffers import RolloutBuffer


class RolloutBufferFTGae(RolloutBuffer):
    """
    Rollout buffer that computes finite-time GAE without storing per-transition
    time indices.

    The finite horizon is reconstructed during the backward pass from the
    episode boundaries already stored in ``episode_starts`` together with the
    final ``dones`` mask passed to ``compute_returns_and_advantage``.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: Union[th.device, str] = "auto",
        gae_lambda: float = 0.95,
        gamma: float = 0.99,
        n_envs: int = 1,
    ):
        self._validate_gae_lambda(gae_lambda)

        super().__init__(buffer_size, observation_space, action_space, device, gae_lambda, gamma, n_envs)

    @staticmethod
    def _validate_gae_lambda(gae_lambda: float) -> None:
        if gae_lambda == 1.0:
            raise ValueError(
                "Invalid configuration: gae_lambda = 1.0 leads to division by zero in the modified GAE weighting formula."
            )

    def _recursion_coefficient(self, remaining_horizon: np.ndarray) -> np.ndarray:
        return self.gamma * self.gae_lambda * (1 - self.gae_lambda ** (remaining_horizon - 1)) / (
            1 - self.gae_lambda ** remaining_horizon
        )

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        """
        Uses finite-time Generalized Advantage Estimation to compute the advantage.

        The factor ``tau - t`` is reconstructed as the number of transitions
        remaining until the current episode segment ends inside the rollout, or
        until the rollout boundary if the episode continues past the buffer.
        """

        last_values = last_values.clone().cpu().numpy().flatten()  # type: ignore[assignment]

        last_gae_lam = np.zeros(self.n_envs, dtype=np.float64)
        remaining_horizon = np.ones(self.n_envs, dtype=np.int64)

        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float64)
                next_values = last_values.astype(np.float64, copy=False)
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1].astype(np.float64, copy=False)
                next_values = self.values[step + 1].astype(np.float64, copy=False)

            rewards = self.rewards[step].astype(np.float64, copy=False)
            values = self.values[step].astype(np.float64, copy=False)
            delta = rewards + self.gamma * next_values * next_non_terminal - values
            recursion_coefficient = self._recursion_coefficient(remaining_horizon)

            last_gae_lam = delta + recursion_coefficient * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam.astype(self.advantages.dtype, copy=False)

            if step > 0:
                # If ``step`` starts a new episode, then ``step - 1`` is the last
                # transition of the previous episode and its remaining horizon is 1.
                remaining_horizon = np.where(self.episode_starts[step] > 0.0, 1, remaining_horizon + 1)

        self.returns = self.advantages + self.values


class RolloutBufferFTGae2(RolloutBufferFTGae):
    """
    Finite-time GAE rollout buffer with a numerically stable recursion
    coefficient.
    """

    @staticmethod
    def _validate_gae_lambda(gae_lambda: float) -> None:
        if gae_lambda <= 0.0:
            raise ValueError(
                "Invalid configuration: gae_lambda must be strictly positive for the finite-time GAE weighting formula."
            )

    def _recursion_coefficient(self, remaining_horizon: np.ndarray) -> np.ndarray:
        horizon = remaining_horizon.astype(np.float64, copy=False)

        if self.gae_lambda == 1.0:
            return self.gamma * (horizon - 1.0) / horizon

        eta = float(np.log(self.gae_lambda))

        if 0.0 < self.gae_lambda < 1.0:
            numerator = np.expm1((horizon - 1.0) * eta)
            denominator = np.expm1(horizon * eta)
            return self.gamma * self.gae_lambda * numerator / denominator

        numerator = -np.expm1(-(horizon - 1.0) * eta)
        denominator = -np.expm1(-horizon * eta)
        return self.gamma * numerator / denominator


class RolloutBufferFTGaeActorOnly(RolloutBufferFTGae2):
    """Use FT-GAE advantages for the actor and truncated-GAE targets for the critic."""

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        # Compute FT-GAE first and retain only the signal consumed by the actor.
        RolloutBufferFTGae2.compute_returns_and_advantage(self, last_values, dones)
        ft_advantages = self.advantages.copy()

        # SB3/SBX's regular rollout-buffer recursion is the truncated-GAE
        # baseline. Its returns are consumed as regression targets by the
        # critic, while its advantages are deliberately discarded here.
        RolloutBuffer.compute_returns_and_advantage(self, last_values, dones)
        self.advantages = ft_advantages


class RolloutBufferFTGaeCriticOnly(RolloutBufferFTGae2):
    """Use truncated-GAE advantages for the actor and FT-GAE targets for the critic."""

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        # Compute FT-GAE first and retain only its value-function target.
        RolloutBufferFTGae2.compute_returns_and_advantage(self, last_values, dones)
        ft_returns = self.returns.copy()

        # Keep the regular truncated-GAE advantages for the actor, then
        # replace only the critic's regression target with the FT-GAE target.
        RolloutBuffer.compute_returns_and_advantage(self, last_values, dones)
        self.returns = ft_returns


class RolloutBufferFTGaeAdaptive(RolloutBufferFTGae2):
    """
    Rollout buffer that applies finite-time GAE only to episode segments that
    end in a terminal ``done``.

    Segments that continue beyond the rollout buffer boundary use the standard
    SB3 GAE recursion coefficient ``gamma * gae_lambda`` so their advantage
    estimates remain bootstrapped in the usual way.
    """

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        """
        Compute advantages with an episode-wise adaptive recursion.

        During the backward pass, ``segment_ends_done`` tracks whether the
        currently visited episode segment ends in a real rollout ``done``. If it
        does, the numerically stable FT-GAE coefficient from
        :class:`RolloutBufferFTGae2` is used. Otherwise, the standard GAE
        coefficient is used.
        """

        last_values = last_values.clone().cpu().numpy().flatten()  # type: ignore[assignment]

        last_gae_lam = np.zeros(self.n_envs, dtype=np.float64)
        remaining_horizon = np.ones(self.n_envs, dtype=np.int64)
        segment_ends_done = dones.astype(bool, copy=True)
        standard_recursion_coefficient = self.gamma * self.gae_lambda

        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float64)
                next_values = last_values.astype(np.float64, copy=False)
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1].astype(np.float64, copy=False)
                next_values = self.values[step + 1].astype(np.float64, copy=False)

            rewards = self.rewards[step].astype(np.float64, copy=False)
            values = self.values[step].astype(np.float64, copy=False)
            delta = rewards + self.gamma * next_values * next_non_terminal - values
            ft_recursion_coefficient = self._recursion_coefficient(remaining_horizon)
            recursion_coefficient = np.where(
                segment_ends_done,
                ft_recursion_coefficient,
                standard_recursion_coefficient,
            )

            last_gae_lam = delta + recursion_coefficient * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam.astype(self.advantages.dtype, copy=False)

            if step > 0:
                previous_step_ends_done = self.episode_starts[step] > 0.0
                remaining_horizon = np.where(previous_step_ends_done, 1, remaining_horizon + 1)
                segment_ends_done = np.where(previous_step_ends_done, True, segment_ends_done)

        self.returns = self.advantages + self.values


class RolloutBufferFTGaeAdaptiveTerminal(RolloutBufferFTGae2):
    """Use FT-GAE only for segments ending in a genuine environment termination."""

    def reset(self) -> None:
        super().reset()
        self.true_terminations = np.zeros((self.buffer_size, self.n_envs), dtype=bool)
        self.termination_recorded = np.zeros(self.buffer_size, dtype=bool)

    def record_terminations(self, dones: np.ndarray, infos: list[dict]) -> None:
        """Record the just-added transition before VecEnv resets can obscure its end."""
        step = self.pos - 1
        if step < 0 or step >= self.buffer_size or self.termination_recorded[step]:
            raise RuntimeError("Termination information must be recorded once after each buffer.add")
        if len(dones) != self.n_envs or len(infos) != self.n_envs:
            raise ValueError("Expected one done and info per environment")
        for env_idx, (done, info) in enumerate(zip(dones, infos)):
            if not done:
                continue
            if "TimeLimit.truncated" not in info or not isinstance(
                info["TimeLimit.truncated"], (bool, np.bool_)
            ):
                raise ValueError(
                    f"VecEnv info for done at step {step}, env {env_idx} lacks a reliable "
                    "boolean TimeLimit.truncated; cannot identify true termination"
                )
            self.true_terminations[step, env_idx] = not info["TimeLimit.truncated"]
        self.termination_recorded[step] = True

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        if not self.full or not np.all(self.termination_recorded):
            raise RuntimeError("Missing termination information for rollout transitions")
        last_values = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = np.zeros(self.n_envs, dtype=np.float64)
        remaining_horizon = np.ones(self.n_envs, dtype=np.int64)
        segment_ends_terminated = self.true_terminations[-1].copy()
        standard_coefficient = self.gamma * self.gae_lambda

        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float64)
                next_values = last_values.astype(np.float64, copy=False)
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1].astype(np.float64, copy=False)
                next_values = self.values[step + 1].astype(np.float64, copy=False)

            delta = (
                self.rewards[step].astype(np.float64, copy=False)
                + self.gamma * next_values * next_non_terminal
                - self.values[step].astype(np.float64, copy=False)
            )
            coefficient = np.where(
                segment_ends_terminated,
                self._recursion_coefficient(remaining_horizon),
                standard_coefficient,
            )
            last_gae_lam = delta + coefficient * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam.astype(self.advantages.dtype, copy=False)

            if step > 0:
                previous_segment_ended = self.episode_starts[step] > 0.0
                remaining_horizon = np.where(previous_segment_ended, 1, remaining_horizon + 1)
                segment_ends_terminated = np.where(
                    previous_segment_ended, self.true_terminations[step - 1], segment_ends_terminated
                )

        self.returns = self.advantages + self.values


class RolloutBufferFTGae3(RolloutBufferFTGae2):
    """
    Finite-time GAE rollout buffer with a numerically stable backward-style
    recursion coefficient.

    The backward-style weighting reverses the usual lambda trade-off, so this
    buffer internally remaps the user-facing parameter to ``2 - gae_lambda``.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: Union[th.device, str] = "auto",
        gae_lambda: float = 0.95,
        gamma: float = 0.99,
        n_envs: int = 1,
    ):
        internal_gae_lambda = 2.0 - gae_lambda
        if internal_gae_lambda <= 0.0:
            raise ValueError(
                "Invalid configuration: RolloutBufferFTGae3 internally uses 2 - gae_lambda, "
                "so the passed gae_lambda must be < 2.0."
            )

        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            gae_lambda=internal_gae_lambda,
            gamma=gamma,
            n_envs=n_envs,
        )

    def _recursion_coefficient(self, remaining_horizon: np.ndarray) -> np.ndarray:
        horizon = remaining_horizon.astype(np.float64, copy=False)

        if self.gae_lambda == 1.0:
            return self.gamma * (horizon - 1.0) / horizon

        eta = float(np.log(self.gae_lambda))

        if 0.0 < self.gae_lambda < 1.0:
            numerator = np.expm1((horizon - 1.0) * eta)
            denominator = np.expm1(horizon * eta)
            return self.gamma * numerator / denominator

        numerator = -np.expm1(-(horizon - 1.0) * eta)
        denominator = -np.expm1(-horizon * eta)
        return (self.gamma / self.gae_lambda) * numerator / denominator
