from math import log2
from numbers import Integral, Real
from typing import Any, Literal, cast

from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.vec_env import VecEnv

from rl_zoo3.custom_buffers.rollout_buffer_ft_gae import RolloutBufferFTGae2, RolloutBufferFTGaeAdaptiveTerminal


class _TerminationTrackingBuffer:
    """Forward SB3's per-step termination information after each buffer write."""

    def __init__(self, buffer: RolloutBufferFTGaeAdaptiveTerminal, callback: BaseCallback) -> None:
        self.buffer = buffer
        self.callback = callback

    def __getattr__(self, name: str) -> Any:
        return getattr(self.buffer, name)

    def add(self, *args: Any, **kwargs: Any) -> None:
        self.buffer.add(*args, **kwargs)
        self.buffer.record_terminations(self.callback.locals["dones"], self.callback.locals["infos"])


class ICPPO(PPO):
    """PPO with geometrically increasing rollout lengths and finite-time GAE.

    The rollout length per environment starts at ``n_steps_start`` and doubles
    when ``gamma**(-2 * completed_cycles / 3)`` crosses a power of two, up to
    ``n_steps_max``. Setting ``n_steps_max_at_transitions`` instead spreads
    the doublings evenly over that many transitions across all environments.
    Both schedules advance after a full rollout and its PPO update.
    ``batch_size`` is the initial size. ``fixed_size`` keeps it constant and
    ``fixed_count`` scales it with the rollout length.
    """

    def __init__(
        self,
        policy: str | type[ActorCriticPolicy],
        env: GymEnv | str | None,
        learning_rate: float | Schedule = 3e-4,
        *,
        n_steps_start: int = 4,
        n_steps_max: int = 1024,
        n_steps_max_at_transitions: int | None = None,
        minibatch_mode: Literal["fixed_size", "fixed_count"] = "fixed_size",
        batch_size: int = 4,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalize_advantage: bool = True,
        rollout_buffer_class: type[RolloutBuffer] | None = None,
        rollout_buffer_kwargs: dict[str, Any] | None = None,
        _init_setup_model: bool = True,
        **kwargs: Any,
    ) -> None:
        if "n_steps" in kwargs:
            raise TypeError("ICPPO sets n_steps from the schedule. Specify n_steps_start instead.")
        for name, steps in (("n_steps_start", n_steps_start), ("n_steps_max", n_steps_max)):
            integer_steps = int(steps) if isinstance(steps, Integral) and not isinstance(steps, bool) else 0
            if integer_steps <= 0 or integer_steps & (integer_steps - 1):
                raise ValueError(f"{name} must be a positive integer power of two")
        if n_steps_start > n_steps_max:
            raise ValueError("n_steps_start must be less than or equal to n_steps_max")
        if n_steps_max_at_transitions is not None and (
            not isinstance(n_steps_max_at_transitions, Integral)
            or isinstance(n_steps_max_at_transitions, bool)
            or n_steps_max_at_transitions <= 0
        ):
            raise ValueError("n_steps_max_at_transitions must be a positive integer")
        if not isinstance(gamma, Real) or not 0 < gamma <= 1 or float(gamma) == 0:
            raise ValueError("ICPPO requires 0 < gamma <= 1")
        if minibatch_mode not in ("fixed_size", "fixed_count"):
            raise ValueError("minibatch_mode must be 'fixed_size' or 'fixed_count'")
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if normalize_advantage and batch_size < 2:
            raise ValueError("batch_size must be greater than 1 when normalize_advantage is enabled")

        self.n_steps_start: int = int(n_steps_start)
        self.n_steps_max: int = int(n_steps_max)
        self.n_steps_max_at_transitions: int | None = (
            int(n_steps_max_at_transitions) if n_steps_max_at_transitions is not None else None
        )
        self.minibatch_mode: Literal["fixed_size", "fixed_count"] = minibatch_mode
        self.initial_batch_size: int = int(batch_size)
        self.completed_cycles: int = 0
        self.completed_rollout_transitions: int = 0
        if env is not None:
            self._validate_initial_batch_size(env.num_envs if isinstance(env, VecEnv) else 1)

        super().__init__(
            policy,
            env,  # type: ignore[arg-type]  # SB3 load supports env=None.
            learning_rate=learning_rate,
            n_steps=self.n_steps_start,
            batch_size=self.initial_batch_size,
            n_epochs=n_epochs,
            gamma=float(gamma),
            gae_lambda=gae_lambda,
            normalize_advantage=normalize_advantage,
            rollout_buffer_class=RolloutBufferFTGae2 if rollout_buffer_class is None else rollout_buffer_class,
            rollout_buffer_kwargs=rollout_buffer_kwargs,
            _init_setup_model=_init_setup_model,
            **kwargs,
        )

    def _validate_initial_batch_size(self, n_envs: int) -> None:
        initial_rollout_size = self.n_steps_start * n_envs
        if initial_rollout_size % self.initial_batch_size:
            raise ValueError(
                f"batch_size ({self.initial_batch_size}) must divide n_envs * n_steps_start ({initial_rollout_size})"
            )

    def _scheduled_n_steps(self) -> int:
        max_level = self.n_steps_max.bit_length() - self.n_steps_start.bit_length()
        # Floor the logarithmic growth with integer arithmetic so exact thresholds
        # are included and arbitrarily large cycle counts do not overflow.
        if self.n_steps_max_at_transitions is not None:
            level = max_level * self.completed_rollout_transitions // self.n_steps_max_at_transitions
        else:
            numerator, denominator = (-log2(self.gamma)).as_integer_ratio()
            level = (2 * self.completed_cycles * numerator) // (3 * denominator)
        return self.n_steps_start << min(level, max_level)

    def _batch_size_for(self, n_steps: int) -> int:
        if self.minibatch_mode == "fixed_count":
            return self.initial_batch_size * (n_steps // self.n_steps_start)
        return self.initial_batch_size

    def _setup_model(self) -> None:
        # SB3 restores saved attributes before calling this method on load.
        self._validate_initial_batch_size(self.n_envs)
        self.n_steps = self._scheduled_n_steps()
        self.batch_size = self._batch_size_for(self.n_steps)
        super()._setup_model()

    def collect_rollouts(
        self, env: VecEnv, callback: BaseCallback, rollout_buffer: RolloutBuffer, n_rollout_steps: int
    ) -> bool:
        collector_buffer = rollout_buffer
        if isinstance(rollout_buffer, RolloutBufferFTGaeAdaptiveTerminal):
            collector_buffer = cast(RolloutBuffer, _TerminationTrackingBuffer(rollout_buffer, callback))
        collected = super().collect_rollouts(env, callback, collector_buffer, n_rollout_steps)
        if collected:
            # SB3 dumps these metrics between collection and training.
            self.logger.record("rollout/cycle_index", self.completed_cycles)
            self.logger.record("rollout/n_steps", rollout_buffer.buffer_size)
            self.logger.record("rollout/fresh_transitions", rollout_buffer.buffer_size * env.num_envs)
            self.logger.record("rollout/batch_size", self.batch_size)
        return collected

    def train(self) -> None:
        super().train()
        self.completed_cycles += 1
        self.completed_rollout_transitions += self.n_steps * self.n_envs
        next_n_steps = self._scheduled_n_steps()
        if next_n_steps != self.n_steps:
            assert self.rollout_buffer_class is not None
            self.rollout_buffer = self.rollout_buffer_class(
                next_n_steps,
                self.observation_space,
                self.action_space,
                device=self.device,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                n_envs=self.n_envs,
                **self.rollout_buffer_kwargs,
            )
            self.n_steps = next_n_steps
            self.batch_size = self._batch_size_for(next_n_steps)
