import csv
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_zoo3.custom_algos.ic_ppo import ICPPO
from rl_zoo3.custom_buffers.rollout_buffer_ft_gae import RolloutBufferFTGae2, RolloutBufferFTGaeAdaptiveTerminal


@pytest.fixture
def make_env():
    envs = []

    def create(n_envs=2):
        env = make_vec_env("CartPole-v1", n_envs=n_envs)
        envs.append(env)
        return env

    yield create
    for env in envs:
        env.close()


@pytest.fixture
def make_model(make_env):
    def create(**kwargs):
        options = dict(gamma=0.5, n_steps_max=8, n_epochs=3, device="cpu", seed=7, policy_kwargs={"net_arch": [8]})
        return ICPPO("MlpPolicy", make_env(), **(options | kwargs))

    return create


class RolloutTrace(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rollouts = []
        self.buffers = []
        self.previous_obs = None

    def _on_rollout_start(self):
        self.start_calls = self.n_calls

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        model = self.model
        buffer = model.rollout_buffer
        assert buffer.full
        assert buffer.pos == model.n_steps == buffer.buffer_size
        if self.previous_obs is not None:
            np.testing.assert_array_equal(buffer.observations[0], self.previous_obs)
        self.previous_obs = model._last_obs.copy()
        self.buffers.append(buffer)
        fresh_transitions = (self.n_calls - self.start_calls) * model.n_envs
        assert fresh_transitions == buffer.rewards.size
        self.rollouts.append((model.completed_cycles, buffer.pos, fresh_transitions, model.batch_size))


@pytest.mark.parametrize(
    ("kwargs", "stages"),
    [
        ({}, {0: 4, 103: 4, 104: 8, 206: 8, 207: 16, 827: 512, 828: 1024, 829: 1024, 10**400: 1024}),
        ({"gamma": 1}, {0: 4, 10**400: 4}),
        ({"n_steps_start": 8, "n_steps_max": 8}, {0: 8, 1000: 8}),
        ({"gamma": 0.5, "n_steps_start": 8}, {0: 8, 2: 16, 3: 32, 12: 1024}),
        ({"gamma": (4 / 7.1) ** 1.5}, {0: 4, 1: 4, 2: 8}),
    ],
)
def test_schedule(kwargs, stages):
    model = ICPPO("MlpPolicy", None, _init_setup_model=False, **kwargs)
    for cycles, expected in stages.items():
        model.completed_cycles = cycles
        assert model._scheduled_n_steps() == expected


@pytest.mark.parametrize(("gamma", "gae_lambda"), [(0.999, 0.98), (1.0, 1.0)])
def test_transition_schedule_thresholds(gamma, gae_lambda):
    model = ICPPO(
        "MlpPolicy",
        None,
        n_steps_start=8,
        n_steps_max=64,
        n_steps_max_at_transitions=121,
        gamma=gamma,
        gae_lambda=gae_lambda,
        _init_setup_model=False,
    )
    stages = {0: 8, 40: 8, 41: 16, 80: 16, 81: 32, 120: 32, 121: 64, 10**400: 64}
    for transitions, expected in stages.items():
        model.completed_rollout_transitions = transitions
        assert model._scheduled_n_steps() == expected


def test_transition_schedule_reaches_cap_with_zoo_lunar_lander_rollouts():
    from hyperparams.python.ppo_ft_gae_comparison import hyperparams

    zoo = hyperparams["LunarLander-v3"]
    model = ICPPO("MlpPolicy", None, gamma=zoo["gamma"], n_steps_max_at_transitions=750_000, _init_setup_model=False)
    stage_starts = {}
    cap_rollouts = 0
    while model.completed_rollout_transitions < zoo["n_timesteps"]:
        n_steps = model._scheduled_n_steps()
        stage_starts.setdefault(n_steps, model.completed_rollout_transitions)
        model.completed_rollout_transitions += n_steps * zoo["n_envs"]
        cap_rollouts += n_steps == 1024
    assert stage_starts == {
        4: 0,
        8: 93_760,
        16: 187_584,
        32: 281_280,
        64: 375_488,
        128: 469_696,
        256: 563_904,
        512: 658_112,
        1024: 756_416,
    }
    assert cap_rollouts == 15


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"n_steps_start": 0}, ValueError, "n_steps_start.*power of two"),
        ({"n_steps_start": True}, ValueError, "n_steps_start.*power of two"),
        ({"n_steps_start": 4.0}, ValueError, "n_steps_start.*power of two"),
        ({"n_steps_max": 12}, ValueError, "n_steps_max.*power of two"),
        ({"n_steps_max": 2}, ValueError, "n_steps_start.*n_steps_max"),
        ({"n_steps_max_at_transitions": 0}, ValueError, "n_steps_max_at_transitions.*positive integer"),
        ({"n_steps_max_at_transitions": 100.0}, ValueError, "n_steps_max_at_transitions.*positive integer"),
        ({"n_steps_max_at_transitions": True}, ValueError, "n_steps_max_at_transitions.*positive integer"),
        ({"gamma": 0}, ValueError, "0 < gamma <= 1"),
        ({"gamma": 1.01}, ValueError, "0 < gamma <= 1"),
        ({"gamma": float("nan")}, ValueError, "0 < gamma <= 1"),
        ({"batch_size": 0}, ValueError, "batch_size.*positive integer"),
        ({"batch_size": 2.0}, ValueError, "batch_size.*positive integer"),
        ({"batch_size": 1}, ValueError, "normalize_advantage"),
        ({"batch_size": 3}, ValueError, "batch_size.*must divide"),
        ({"batch_size": 8}, ValueError, "batch_size.*must divide"),
        ({"n_steps_start": 1, "batch_size": 1}, ValueError, "normalize_advantage"),
        ({"minibatch_mode": "unknown"}, ValueError, "minibatch_mode"),
        ({"n_steps": 4}, TypeError, "Specify n_steps_start"),
    ],
)
def test_invalid_parameters(kwargs, error, message):
    with pytest.raises(error, match=message):
        ICPPO("MlpPolicy", "CartPole-v1", **kwargs)


def test_single_environment_defaults(make_env):
    env = make_env(n_envs=1)
    model = ICPPO("MlpPolicy", env)
    assert ICPPO.__bases__ == (PPO,)
    assert model.n_steps == model.batch_size == 4
    assert type(model.rollout_buffer) is RolloutBufferFTGae2

    model = ICPPO("MlpPolicy", env, n_steps_start=1, batch_size=1, normalize_advantage=False, n_epochs=1)
    model.learn(1)
    assert model.completed_cycles == 1


@pytest.mark.parametrize("mode", ["fixed_size", "fixed_count"])
@pytest.mark.parametrize(("gamma", "transition_target"), [(0.5, None), (1.0, 16)])
def test_real_rollouts_minibatches_optimizer_and_logs(mode, gamma, transition_target, make_model, monkeypatch, tmp_path):
    model = make_model(
        minibatch_mode=mode, batch_size=4, target_kl=None, gamma=gamma, n_steps_max_at_transitions=transition_target
    )
    trace = RolloutTrace()
    minibatches = defaultdict(list)
    optimizer_steps = Counter()
    original_get = RolloutBufferFTGae2.get

    def traced_get(buffer, batch_size=None):
        sizes = []
        minibatches[model.completed_cycles].append(sizes)
        for batch in original_get(buffer, batch_size):
            sizes.append(len(batch.observations))
            assert len(batch.returns) == len(batch.advantages) == sizes[-1]
            yield batch

    monkeypatch.setattr(RolloutBufferFTGae2, "get", traced_get)
    model.policy.optimizer.register_step_post_hook(lambda *_: optimizer_steps.update([model.completed_cycles]))
    model.set_logger(configure(str(tmp_path), ["csv"]))
    model.learn(48, callback=trace)
    assert model.completed_cycles == 4
    assert model.num_timesteps == model.completed_rollout_transitions == 48
    assert model.n_epochs == 3
    assert trace.buffers[0] is trace.buffers[1]
    assert trace.buffers[1] is not trace.buffers[2]
    assert trace.buffers[2] is trace.buffers[3] is model.rollout_buffer

    expected_rollouts = []
    for cycle, n_steps in enumerate([4, 4, 8, 8]):
        transitions = 2 * n_steps
        batch_size = 4 if mode == "fixed_size" else 4 * (n_steps // 4)
        n_batches = transitions // batch_size
        expected_rollouts.append((cycle, n_steps, transitions, batch_size))
        assert minibatches[cycle] == [[batch_size] * n_batches for _ in range(3)]
        assert optimizer_steps[cycle] == 3 * n_batches
    assert trace.rollouts == expected_rollouts

    keys = ("cycle_index", "n_steps", "fresh_transitions", "batch_size")
    with (tmp_path / "progress.csv").open(newline="") as csv_file:
        logged_rollouts = [tuple(int(row[f"rollout/{key}"]) for key in keys) for row in csv.DictReader(csv_file)]
    assert logged_rollouts == expected_rollouts


@pytest.mark.parametrize("abort_at", [1, 8])
@pytest.mark.parametrize(("gamma", "max_steps", "transition_target"), [(0.25, 8, None), (1.0, 16, 16)])
def test_aborted_rollout_does_not_count(make_model, abort_at, gamma, max_steps, transition_target):
    class StopCollection(BaseCallback):
        def _on_step(self):
            return self.n_calls < abort_at

    model = make_model(gamma=gamma, n_steps_max=max_steps, n_steps_max_at_transitions=transition_target)
    model.learn(8)
    assert model.completed_cycles == 1
    assert model.n_steps == 8
    optimizer_steps = []
    model.policy.optimizer.register_step_post_hook(lambda *_: optimizer_steps.append(True))
    model.learn(16, callback=StopCollection(), reset_num_timesteps=False)
    assert model.num_timesteps == 8 + 2 * abort_at
    assert model.completed_cycles == 1
    assert model.completed_rollout_transitions == 8
    assert model._scheduled_n_steps() == model.n_steps == 8
    assert model.rollout_buffer.pos == abort_at - 1
    assert not optimizer_steps


def test_target_kl_early_stop_completes_cycle(make_model, monkeypatch):
    model = make_model(gamma=0.25, target_kl=0.01)
    original_evaluate = model.policy.evaluate_actions
    evaluations = []
    optimizer_steps = []

    def evaluate(*args):
        values, log_prob, entropy = original_evaluate(*args)
        evaluations.append(True)
        return values, log_prob + (len(evaluations) > 1), entropy

    monkeypatch.setattr(model.policy, "evaluate_actions", evaluate)
    model.policy.optimizer.register_step_post_hook(lambda *_: optimizer_steps.append(True))
    model.learn(8)
    assert len(evaluations) == 2
    assert len(optimizer_steps) == 1
    assert model.completed_cycles == 1
    assert model.n_steps == 8


def reference_ft_returns(rewards, values, episode_starts, last_values, dones, gamma, gae_lambda):
    """Average explicit n-step targets over the available horizon."""
    n_steps, n_envs = rewards.shape
    targets = np.empty_like(values)
    for env_idx in range(n_envs):
        for start in range(n_steps):
            returns = []
            for end in range(start + 1, n_steps + 1):
                terminal = episode_starts[end, env_idx] if end < n_steps else dones[env_idx]
                bootstrap_value = values[end, env_idx] if end < n_steps else last_values[env_idx]
                discounted_rewards = sum(gamma ** (step - start) * rewards[step, env_idx] for step in range(start, end))
                returns.append(discounted_rewards + (0 if terminal else gamma ** (end - start) * bootstrap_value))
                if terminal:
                    break
            targets[start, env_idx] = np.average(returns, weights=gae_lambda ** np.arange(len(returns)))
    return targets


def check_ft_buffer(model, n_steps, gae_lambda):
    buffer = model.rollout_buffer
    assert type(buffer) is RolloutBufferFTGae2
    assert buffer.buffer_size == model.n_steps == n_steps
    assert buffer.n_envs == 2
    assert buffer.device == model.device == th.device("cpu")
    assert buffer.gamma == model.gamma == 0.25
    assert buffer.gae_lambda == model.gae_lambda == gae_lambda
    assert buffer.observation_space is model.observation_space
    assert buffer.action_space is model.action_space

    rewards = np.arange(1, 2 * n_steps + 1, dtype=np.float32).reshape(n_steps, 2) / 2
    values = rewards / 3 - 1
    episode_starts = np.zeros((n_steps, 2), dtype=bool)
    episode_starts[0] = True
    episode_starts[2, 0] = True
    last_values = np.array([123, 14], dtype=np.float32)
    dones = np.array([True, False])
    observations = np.zeros((2, *model.observation_space.shape), dtype=np.float32)
    buffer.reset()
    for step in range(n_steps):
        buffer.add(observations, np.zeros(2), rewards[step], episode_starts[step], th.tensor(values[step]), th.zeros(2))
    buffer.compute_returns_and_advantage(th.tensor(last_values), dones)
    expected = reference_ft_returns(rewards, values, episode_starts, last_values, dones, model.gamma, gae_lambda)
    np.testing.assert_allclose(buffer.returns, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(buffer.advantages, expected - values, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("gae_lambda", [0.8, 1.0])
def test_ft_gae_before_and_after_resize(make_model, gae_lambda):
    model = make_model(gamma=0.25, gae_lambda=gae_lambda)
    check_ft_buffer(model, 4, gae_lambda)
    model.learn(8)
    check_ft_buffer(model, 8, gae_lambda)


class TaggedRolloutBuffer(RolloutBuffer):
    def __init__(self, *args, tag, **kwargs):
        super().__init__(*args, **kwargs)
        self.tag = tag


def test_custom_buffer_type_and_kwargs_survive_resize(make_model):
    model = make_model(gamma=0.25, rollout_buffer_class=TaggedRolloutBuffer, rollout_buffer_kwargs={"tag": "test"})
    initial_buffer = model.rollout_buffer
    trace = RolloutTrace()
    model.learn(24, callback=trace)
    assert trace.buffers[0] is initial_buffer
    assert trace.buffers[1] is model.rollout_buffer
    for n_steps, buffer in zip([4, 8], trace.buffers, strict=True):
        assert type(buffer) is TaggedRolloutBuffer
        assert buffer.tag == "test"
        assert buffer.buffer_size == n_steps


class ShortEpisode(gym.Env):
    observation_space = gym.spaces.Box(0, 2, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, terminate):
        self.terminate = terminate

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.array([0], dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        return np.array([self.steps], dtype=np.float32), 1.0, self.terminate and self.steps == 2, False, {}


def test_adaptive_terminal_buffer_distinguishes_termination_from_timeout():
    env = DummyVecEnv([lambda: ShortEpisode(True), lambda: gym.wrappers.TimeLimit(ShortEpisode(False), 2)])
    try:
        model = ICPPO(
            "MlpPolicy", env, n_steps_max=8, gamma=0.25, n_epochs=1, rollout_buffer_class=RolloutBufferFTGaeAdaptiveTerminal
        )
        trace = RolloutTrace()
        model.learn(24, callback=trace)
        for buffer in trace.buffers:
            assert type(buffer) is RolloutBufferFTGaeAdaptiveTerminal
            assert buffer.termination_recorded.all()
            np.testing.assert_array_equal(buffer.true_terminations[:, 0], np.arange(buffer.buffer_size) % 2 == 1)
            assert not buffer.true_terminations[:, 1].any()
    finally:
        env.close()


@pytest.mark.parametrize(("gamma", "transition_target"), [(0.5, None), (1.0, 32)])
def test_save_load_and_continue_at_stage_boundary(make_model, make_env, monkeypatch, tmp_path, gamma, transition_target):
    options = dict(n_steps_max=16, minibatch_mode="fixed_count", gamma=gamma, n_steps_max_at_transitions=transition_target)
    uninterrupted = make_model(**options)
    expected = RolloutTrace()
    uninterrupted.learn(96, callback=expected)

    split = make_model(**options)
    before = RolloutTrace()
    split.learn(16, callback=before)
    checkpoint = tmp_path / "ic_ppo.zip"
    split.save(checkpoint)
    loaded = ICPPO.load(checkpoint, env=make_env(), device="cpu")

    assert loaded.completed_cycles == 2
    assert loaded.num_timesteps == loaded.completed_rollout_transitions == 16
    assert loaded.n_steps_max_at_transitions == transition_target
    assert loaded.initial_batch_size == 4
    assert loaded.batch_size == 8
    assert loaded.n_steps == loaded.rollout_buffer.buffer_size == 8
    assert type(loaded.rollout_buffer) is RolloutBufferFTGae2
    assert (loaded.n_steps_start, loaded.n_steps_max, loaded.gamma, loaded.minibatch_mode) == (4, 16, gamma, "fixed_count")

    first_rollout_minibatches = []
    original_get = loaded.rollout_buffer.get

    def traced_get(batch_size=None):
        for batch in original_get(batch_size):
            first_rollout_minibatches.append(len(batch.observations))
            yield batch

    monkeypatch.setattr(loaded.rollout_buffer, "get", traced_get)
    after = RolloutTrace()
    loaded.learn(80, callback=after, reset_num_timesteps=False)
    assert after.rollouts[0] == (2, 8, 16, 8)
    assert first_rollout_minibatches == [8] * (loaded.n_epochs * 2)
    assert before.rollouts + after.rollouts == expected.rollouts
    assert loaded.completed_cycles == uninterrupted.completed_cycles == 5
    assert loaded.num_timesteps == uninterrupted.num_timesteps == 96
    assert loaded.completed_rollout_transitions == uninterrupted.completed_rollout_transitions == 96
    assert (loaded.n_steps, loaded.batch_size) == (uninterrupted.n_steps, uninterrupted.batch_size)


def test_train_cli_uses_yaml_and_overrides(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "train.py",
            "--algo",
            "ic_ppo",
            "--env",
            "CartPole-v1",
            "--n-timesteps",
            "96",
            "--eval-freq",
            "-1",
            "--device",
            "cpu",
            "--num-threads",
            "1",
            "--seed",
            "7",
            "--log-folder",
            str(tmp_path),
            "--hyperparams",
            "n_steps_max:8",
            "minibatch_mode:'fixed_count'",
            "gamma:0.25",
            "n_epochs:1",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (checkpoint,) = tmp_path.glob("ic_ppo/CartPole-v1_*/CartPole-v1.zip")
    model = ICPPO.load(checkpoint, device="cpu")
    assert model.n_envs == model.initial_batch_size == 8
    assert model.n_steps_start == 4
    assert model.n_steps == model.n_steps_max == 8
    assert model.minibatch_mode == "fixed_count"
    assert model.completed_cycles == 2
    assert model.batch_size == 16
    assert model.num_timesteps == 96
