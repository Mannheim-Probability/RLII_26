"""Checks for the data-only initializer boundary and frozen evaluation harness."""

import copy
import json

import numpy as np
import pytest
from stable_baselines3 import PPO
import torch

from scripts import evaluate_one_shot_supplychain as harness


@pytest.fixture
def payload():
    tensors = {name: dict(shape=shape, default=0.0, entries=[]) for name, shape in harness.SHAPES.items()}
    tensors["log_std"]["entries"] = [[0, -20.0]]
    return dict(format=harness.FORMAT, design="Synthetic test fixture; not Astra output", tensors=tensors)


def test_policy_roundtrip(payload, tmp_path):
    payload["tensors"]["action_net.bias"]["entries"] = [[0, 0.125]]
    state, _ = harness.parse_initializer(json.dumps(payload).encode())
    model = harness.make_model(state)
    for name, actual in model.policy.state_dict().items():
        assert torch.equal(actual, state[name])
    obs, _ = harness.SupplyChainNonS6Env(lead_time_mean=60).reset(seed=10)
    assert model.predict(obs, deterministic=True)[0][0] == np.float32(0.125)
    before = harness.policy_hash(model)
    model.save(tmp_path / "policy.zip")
    restored = PPO.load(tmp_path / "policy.zip", device="cpu")
    assert harness.policy_hash(restored) == before
    assert restored.predict(obs, deterministic=True)[0][0] == np.float32(0.125)
    assert all(not parameter.requires_grad for parameter in model.policy.parameters())
    model.get_env().close()


@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "extra",
        "shape",
        "bool_index",
        "negative_index",
        "duplicate",
        "nonzero_default",
        "nan",
        "overflow",
        "underflow",
        "zero_sigma",
        "infinite_sigma",
    ],
)
def test_reject_invalid_initializer(payload, corruption):
    value = copy.deepcopy(payload)
    tensors = value["tensors"]
    bias = tensors["action_net.bias"]
    if corruption == "missing":
        tensors.pop("log_std")
    elif corruption == "extra":
        tensors["surprise"] = bias
    elif corruption == "shape":
        bias["shape"] = [True]
    elif corruption == "bool_index":
        bias["entries"] = [[False, 1]]
    elif corruption == "negative_index":
        bias["entries"] = [[-1, 1]]
    elif corruption == "duplicate":
        bias["entries"] = [[0, 1], [0, 2]]
    elif corruption == "nonzero_default":
        bias["default"] = 1
    elif corruption == "nan":
        bias["entries"] = [[0, float("nan")]]
    elif corruption == "overflow":
        bias["entries"] = [[0, 1e100]]
    elif corruption == "underflow":
        bias["entries"] = [[0, 1e-100]]
    elif corruption == "zero_sigma":
        tensors["log_std"]["entries"] = [[0, -1000]]
    elif corruption == "infinite_sigma":
        tensors["log_std"]["entries"] = [[0, 1000]]
    with pytest.raises(ValueError):
        harness.parse_initializer(json.dumps(value).encode())


def test_duplicate_json_keys_and_lunar_format(payload):
    raw = json.dumps(payload).replace('"format":', '"format": "duplicate", "format":', 1)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        harness.parse_initializer(raw.encode())
    payload["format"] = "sb3-lunarlander-sparse-v1"
    with pytest.raises(ValueError, match="LunarLander"):
        harness.parse_initializer(json.dumps(payload).encode())


def test_accounting_and_repeatability(payload):
    torch.set_num_threads(1)
    payload["tensors"]["value_net.bias"]["entries"] = [[0, 5.0]]
    state, _ = harness.parse_initializer(json.dumps(payload).encode())
    model = harness.make_model(state)
    before = harness.policy_hash(model)
    seeds = [123]
    first = harness.evaluate(model, "stochastic", seeds, [456])
    records = []
    second = harness.evaluate(model, "stochastic", seeds, [456], records)
    baseline = harness.evaluate(model, "never_order", seeds, [456])
    assert first == second
    assert first[0]["episode_return"] == baseline[0]["episode_return"]
    assert first[0]["steps"] == 1100
    assert first[0]["ordered"] == 0
    assert first[0]["accounting_ok"]
    assert before == harness.policy_hash(model)
    assert records[0]["returns"][0] == pytest.approx(first[0]["episode_return"])
    assert records[0]["terminal_value"] == 5.0
    assert np.all(records[0]["predictions"] == 5.0)
    assert records[0]["phases"][0] == "warmup"
    assert len(records[0]["returns"]) == 1100
    model.get_env().close()


def test_critic_returns_and_episode_clustered_comparison(tmp_path):
    targets = harness.remaining_returns([1.0, -2.0, 5.0])
    np.testing.assert_array_equal(targets, [4.0, 3.0, 5.0])
    records = [
        dict(
            episode=i,
            predictions=targets.copy(),
            returns=targets.copy(),
            calendar=targets + 2,
            phases=np.array(["warmup", "introduction", "maturity"]),
            terminal_value=0.0,
        )
        for i in [1, 2]
    ]
    summary = harness.write_critic_artifacts(records, tmp_path)
    assert summary["errors"]["rmse"] == 0
    assert summary["criterion_met"]
    calendar_difference = summary["baselines"]["calendar"]["episode_paired_mse_difference"]
    assert calendar_difference["n"] == 2  # episodes, not the six correlated timesteps
    assert calendar_difference["upper95_one_sided"] == -4
    with np.load(tmp_path / "critic_trajectories.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["returns"][0], targets)
    assert len((tmp_path / "critic_steps.csv").read_text().splitlines()) == 7


def test_confidence_bounds():
    assert harness.statistics([1])["lower95_one_sided"] is None
    constant = harness.statistics([400] * 100)
    assert constant["lower95_one_sided"] == 400
    varying = harness.statistics([399, 400, 401])
    assert varying["mean"] == 400
    assert varying["lower95_one_sided"] < 400


def test_video_crosses_episode_boundary(payload, tmp_path, monkeypatch):
    import imageio.v2 as imageio

    state, _ = harness.parse_initializer(json.dumps(payload).encode())
    model = harness.make_model(state)
    reset_steps = []

    def small_frame(env):
        reset_steps.append(env.step_count)
        return np.full((16, 16, 3), env.step_count % 255, dtype=np.uint8)

    monkeypatch.setattr(harness.SupplyChainNonS6Env, "render", small_frame)
    path = tmp_path / "policy.mp4"
    video = harness.record_video(model, path, steps=1101, fps=30, seed=99, deterministic=False)
    assert video["frames"] == 1101
    assert [segment["frames"] for segment in video["segments"]] == [1100, 1]
    assert [segment["complete"] for segment in video["segments"]] == [True, False]
    assert reset_steps[1099:] == [1100, 1]
    with imageio.get_reader(path) as reader:
        assert reader.count_frames() == 1101
    model.get_env().close()
