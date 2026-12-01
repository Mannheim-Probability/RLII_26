"""Reuse the Zoo PPO configuration with an experiment-specific rollout length."""

from inspect import signature
from pathlib import Path

import yaml
from stable_baselines3 import PPO

with (Path(__file__).resolve().parents[1] / "ppo.yml").open(encoding="utf-8") as config_file:
    zoo_ppo = yaml.safe_load(config_file)

default_batch_size = signature(PPO.__init__).parameters["batch_size"].default
hyperparams = {}
for env_id in ("MountainCar-v0", "LunarLander-v3"):
    params = {key: value for key, value in zoo_ppo[env_id].items() if key != "n_steps"}
    # MountainCar inherits PPO's batch size, while ICPPO has a smaller default.
    params.setdefault("batch_size", default_batch_size)
    params["rollout_buffer_class"] = "rl_zoo3.custom_buffers.rollout_buffer_ft_gae.RolloutBufferFTGae2"
    hyperparams[env_id] = params
