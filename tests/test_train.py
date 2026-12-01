import os
import shlex
import subprocess
from importlib.metadata import version

import pytest


def _assert_eq(left, right):
    assert left == right, f"{left} != {right}"


N_STEPS = 100

ALGOS = ("ppo", "a2c", "dqn", "ic_dqn")
# 'BreakoutNoFrameskip-v4'
ENV_IDS = ("CartPole-v1",)

experiments = {f"{algo}-{env_id}": (algo, env_id) for algo in ALGOS for env_id in ENV_IDS}
# Test for vecnormalize and frame-stack
experiments["ppo-BipedalWalkerHardcore-v3"] = ("ppo", "BipedalWalkerHardcore-v3")
# Test for SAC
experiments["sac-Pendulum-v1"] = ("sac", "Pendulum-v1")
# for TD3
experiments["td3-Pendulum-v1"] = ("td3", "Pendulum-v1")
experiments["td3_target_interval-Pendulum-v1"] = ("td3_target_interval", "Pendulum-v1")
experiments["ic_td3-Pendulum-v1"] = ("ic_td3", "Pendulum-v1")
experiments["ic_td3_delayed_actor_target-Pendulum-v1"] = ("ic_td3_delayed_actor_target", "Pendulum-v1")
experiments["ic_td3_polyak-Pendulum-v1"] = ("ic_td3_polyak", "Pendulum-v1")
# for DDPG
experiments["ddpg-Pendulum-v1"] = ("ddpg", "Pendulum-v1")
experiments["ddpg_target_interval-Pendulum-v1"] = ("ddpg_target_interval", "Pendulum-v1")
experiments["ic_ddpg-Pendulum-v1"] = ("ic_ddpg", "Pendulum-v1")


@pytest.mark.parametrize("experiment", experiments.keys())
def test_train(tmp_path, experiment):
    algo, env_id = experiments[experiment]

    cmd = f"python train.py -n {N_STEPS} --algo {algo} --env {env_id} --log-folder {tmp_path} "
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)


def test_continue_training(tmp_path):
    algo = "a2c"
    if version("gymnasium") > "0.29.1":
        # See https://github.com/DLR-RM/stable-baselines3/pull/1837#issuecomment-2457322341
        # obs bounds have changed...
        env_id = "CartPole-v1"
    else:
        env_id = "Pendulum-v1"

    cmd = (
        f"python train.py -n {N_STEPS} --algo {algo} --env {env_id} --log-folder {tmp_path} "
        f"-i rl-trained-agents/a2c/{env_id}_1/{env_id}.zip"
    )
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)


def test_save_load_replay_buffer(tmp_path):
    algo, env_id = "sac", "Pendulum-v1"
    cmd = (
        f"python train.py -n {N_STEPS} --algo {algo} --env {env_id} --log-folder {tmp_path} "
        "--save-replay-buffer -params buffer_size:1000 --env-kwargs g:8.0 --eval-env-kwargs g:5.0 "
    )
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)

    assert os.path.isfile(os.path.join(tmp_path, "sac/Pendulum-v1_1/replay_buffer.pkl"))

    saved_model = os.path.join(tmp_path, "sac/Pendulum-v1_1/Pendulum-v1.zip")
    cmd += f"-i {saved_model}"

    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)


def test_parallel_train(tmp_path):
    cmd = (
        f"python train.py -n 1000 --algo sac --env Pendulum-v1 --log-folder {tmp_path} "
        # Test custom argument for the monitor too
        "-params monitor_kwargs:'dict(info_keywords=(\"TimeLimit.truncated\",))' "
        "callback:\"'rl_zoo3.callbacks.ParallelTrainCallback'\""
    )
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)


def test_custom_yaml(tmp_path):
    cmd = (
        f"python train.py -n {N_STEPS} --algo ppo --env CartPole-v1 --log-folder {tmp_path} "
        # Use A2C hyperparams for ppo
        "-conf hyperparams/a2c.yml "
        "-params n_envs:2 n_steps:50 n_epochs:2 batch_size:4 "
        # Test custom policy
        "policy:\"'stable_baselines3.ppo.MlpPolicy'\""
    )
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)


@pytest.mark.parametrize("config_file", ["hyperparams.python.ppo_config_example", "hyperparams/python/ppo_config_example.py"])
def test_python_config_file(tmp_path, config_file):
    # Use the example python config file for training
    cmd = (
        f"python train.py -n {N_STEPS} --algo ppo --env MountainCarContinuous-v0 --log-folder {tmp_path} "
        f"-conf {config_file} "
    )
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)


def test_default_hyperparameters(tmp_path):
    # Test that 'default' hyperparameters are used when env-specific ones are missing.
    # Create a custom config file with a 'default' entry but no specific env entry.
    config_content = """
default:
  policy: 'MlpPolicy'
  n_timesteps: 200
  n_steps: 32
"""
    config_path = tmp_path / "default_hyperparams.yml"
    config_path.write_text(config_content)

    cmd = f"python train.py -n {N_STEPS} --algo ppo --env CartPole-v1 --log-folder {tmp_path} " f"-conf {config_path} "
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 0)

    missing_default_config_content = """
CartPole-v1:
  policy: 'MlpPolicy'
  n_timesteps: 200
"""
    missing_default_config_path = tmp_path / "missing_default_hyperparams.yml"
    missing_default_config_path.write_text(missing_default_config_content)

    cmd = (
        f"python train.py -n {N_STEPS} --algo ppo --env Pendulum-v1 --log-folder {tmp_path} "
        f"-conf {missing_default_config_path} "
    )
    return_code = subprocess.call(shlex.split(cmd))
    _assert_eq(return_code, 1)


def test_gym_packages(tmp_path):
    # Update python path so the test_env package is found
    env_variables = os.environ.copy()
    python_path = env_variables.get("PYTHONPATH", "") + ":tests/dummy_env"
    env_variables["PYTHONPATH"] = python_path

    # Test gym packages
    cmd = (
        f"python train.py -n {N_STEPS} --algo ppo --env TestEnv-v0 --log-folder {tmp_path} "
        f"--gym-packages test_env --conf-file test_env.config "
    )
    return_code = subprocess.call(shlex.split(cmd), env=env_variables)
    _assert_eq(return_code, 0)


@pytest.mark.parametrize("exact_tags", [False, True])
def test_wandb_log_path_and_finish(tmp_path, monkeypatch, exact_tags):
    import importlib
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    training = importlib.import_module("rl_zoo3.train")
    calls = []
    paths = []
    wandb_tags = []
    run = SimpleNamespace(
        config=SimpleNamespace(setdefaults=lambda values: None),
        finish=lambda: calls.append("finish"),
    )

    def experiment_manager(args, algo, env_id, log_folder, tensorboard_log, *positional, **kwargs):
        paths.append(Path(tensorboard_log))
        return SimpleNamespace(
            setup_experiment=lambda: (object(), {}),
            learn=lambda model: calls.append("learn"),
            save_trained_model=lambda model: calls.append("save"),
        )

    def init_run(**kwargs):
        wandb_tags.extend(kwargs["tags"])
        return run

    monkeypatch.chdir(tmp_path)
    argv = ["train.py", "--algo", "ppo", "--env", "CartPole-v1", "--seed", "0", "--track", "--wandb-tags", "experiment-tag"]
    if exact_tags:
        argv.append("--wandb-exact-tags")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init_run))
    monkeypatch.setattr(training, "ExperimentManager", experiment_manager)
    training.train()

    assert paths[0].is_absolute()
    assert paths[0].parent == tmp_path / "runs"
    assert calls == ["learn", "save", "finish"]
    assert wandb_tags == (["experiment-tag"] if exact_tags else ["experiment-tag", f"v{training.sb3.__version__}"])
