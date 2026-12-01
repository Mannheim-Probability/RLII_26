"""Evaluate a frozen sparse Astra initializer; never train or repair weights.

Run from the repository root:
    .venv/bin/python -m scripts.evaluate_one_shot_supplychain astra_weights.json
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

# rgb_array rendering needs no window or audio device.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
import numpy as np
from scipy.stats import t as student_t
import stable_baselines3 as sb3
from stable_baselines3 import PPO
import torch

from rl_zoo3.custom_envs.supply_chain_nons6 import SupplyChainNonS6Env


FORMAT = "sb3-supplychain-nons6-lead60-sparse-v1"
SOURCE_SHA256 = "518af550d357a93c26c4b42794eb4a293a124d220d7529e50dd6f179702752df"
SHAPES = {
    "log_std": [1],
    "mlp_extractor.policy_net.0.weight": [64, 310],
    "mlp_extractor.policy_net.0.bias": [64],
    "mlp_extractor.policy_net.2.weight": [64, 64],
    "mlp_extractor.policy_net.2.bias": [64],
    "mlp_extractor.value_net.0.weight": [64, 310],
    "mlp_extractor.value_net.0.bias": [64],
    "mlp_extractor.value_net.2.weight": [64, 64],
    "mlp_extractor.value_net.2.bias": [64],
    "action_net.weight": [1, 64],
    "action_net.bias": [1],
    "value_net.weight": [1, 64],
    "value_net.bias": [1],
}
FEATURE_KEYS = [
    "days_from_release",
    "demand",
    "demand_forecast",
    "in_transit",
    "inventory",
    "lifecycle_progress",
    "order_history",
    "shipment_features",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def float32_number(value: Any, location: str) -> np.float32:
    if type(value) not in (int, float):
        raise ValueError(f"{location}: expected a number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{location}: outside float32 range") from exc
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        converted = np.float32(number)
    if not np.isfinite(converted) or (number != 0 and converted == 0):
        raise ValueError(f"{location}: not a finite non-underflowing float32 value")
    return converted


def parse_initializer(raw: bytes) -> tuple[dict[str, torch.Tensor], str]:
    """Strict data-only parser. Validate all tensors before modifying a policy."""
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(payload, dict) or set(payload) != {"format", "design", "tensors"}:
        raise ValueError("Root must contain exactly format, design, and tensors")
    if payload["format"] != FORMAT:
        raise ValueError(f"Expected format {FORMAT!r}; LunarLander weights are incompatible")
    if not isinstance(payload["design"], str):
        raise ValueError("design must be a string")
    tensors = payload["tensors"]
    if not isinstance(tensors, dict) or set(tensors) != set(SHAPES):
        raise ValueError("tensors must contain exactly the 13 specified parameter names")
    state = {}
    for name, shape in SHAPES.items():
        spec = tensors[name]
        if not isinstance(spec, dict) or set(spec) != {"shape", "default", "entries"}:
            raise ValueError(f"{name}: expected exactly shape, default, entries")
        if not isinstance(spec["shape"], list) or any(type(dim) is not int for dim in spec["shape"]) or spec["shape"] != shape:
            raise ValueError(f"{name}: expected shape {shape}")
        default = float32_number(spec["default"], f"{name}.default")
        if default != 0:
            raise ValueError(f"{name}: default must be zero")
        if not isinstance(spec["entries"], list):
            raise ValueError(f"{name}: entries must be a list")
        array = np.zeros(shape, dtype=np.float32)
        seen = set()
        for entry in spec["entries"]:
            if not isinstance(entry, list) or len(entry) != len(shape) + 1:
                raise ValueError(f"{name}: invalid entry {entry!r}")
            coordinates = tuple(entry[:-1])
            if any(type(i) is not int or not 0 <= i < dim for i, dim in zip(coordinates, shape, strict=True)):
                raise ValueError(f"{name}: invalid coordinates {coordinates}")
            if coordinates in seen:
                raise ValueError(f"{name}: duplicate coordinates {coordinates}")
            seen.add(coordinates)
            array[coordinates] = float32_number(entry[-1], f"{name}{coordinates}")
        state[name] = torch.from_numpy(array)
    sigma = state["log_std"].exp()
    if not torch.isfinite(sigma).all() or not (sigma > 0).all():
        raise ValueError("log_std must yield finite, strictly positive float32 sigma")
    return state, payload["design"]


def make_model(state: dict[str, torch.Tensor]) -> PPO:
    env = SupplyChainNonS6Env(lead_time_mean=60)
    if list(env.observation_space.spaces) != FEATURE_KEYS:
        raise RuntimeError("Observation key order differs from the frozen prompt")
    if env.demand_forecast_horizons.tolist() != [0, 30, 61, 75, 90]:
        raise RuntimeError("Forecast horizons differ from the frozen prompt")
    # n_steps and batch_size only satisfy PPO's constructor. learn() is never called.
    model = PPO(
        "MultiInputPolicy",
        env,
        device="cpu",
        seed=0,
        n_steps=2,
        batch_size=2,
        gamma=1.0,
        policy_kwargs={
            "net_arch": dict(pi=[64, 64], vf=[64, 64]),
            "activation_fn": torch.nn.Tanh,
            "ortho_init": False,
            "share_features_extractor": True,
            "squash_output": False,
        },
        use_sde=False,
    )
    actual = {key: list(value.shape) for key, value in model.policy.state_dict().items()}
    if actual != SHAPES:
        raise RuntimeError(f"Installed SB3 policy layout differs: {actual}")
    model.policy.load_state_dict(state, strict=True)
    model.policy.requires_grad_(False)
    model.policy.set_training_mode(False)
    model.policy.action_net.register_forward_hook(check_finite_mean)
    return model


def check_finite_mean(module: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
    # Validation only: do not let SB3 clipping hide an overflowed Gaussian mean.
    if not torch.isfinite(output).all():
        raise RuntimeError("Actor produced a nonfinite Gaussian mean")


def policy_hash(model: PPO) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def statistics(values: list[float]) -> dict[str, Any]:
    samples = np.asarray(values, dtype=np.float64)
    n = len(samples)
    mean = float(samples.mean())
    if n < 2:
        return dict(n=n, mean=mean, std=None, ci95=None, lower95_one_sided=None, upper95_one_sided=None)
    std = float(samples.std(ddof=1))
    sem = std / math.sqrt(n)
    radius = float(student_t.ppf(0.975, n - 1)) * sem
    return dict(
        n=n,
        mean=mean,
        std=std,
        ci95=[mean - radius, mean + radius],
        lower95_one_sided=mean - float(student_t.ppf(0.95, n - 1)) * sem,
        upper95_one_sided=mean + float(student_t.ppf(0.95, n - 1)) * sem,
    )


def choose_action(model: PPO, obs: dict, mode: str) -> np.ndarray:
    if mode == "never_order":
        return np.zeros(1, dtype=np.float32)
    if mode == "forecast_only":
        return np.array([float(obs["demand_forecast"][2]) / 10], dtype=np.float32)
    action, _ = model.predict(obs, deterministic=mode == "deterministic")
    if action.shape != (1,) or not np.isfinite(action).all() or not 0 <= action[0] <= 1:
        raise RuntimeError(f"Policy produced an invalid action: {action}")
    return action


def predict_value(model: PPO, obs: dict) -> float:
    with torch.inference_mode():
        tensor_obs, _ = model.policy.obs_to_tensor(obs)
        value = float(model.policy.predict_values(tensor_obs).item())
    if not math.isfinite(value):
        raise RuntimeError("Critic produced a nonfinite value")
    return value


def remaining_returns(rewards: list[float]) -> np.ndarray:
    """Include the current reward; gamma=1, terminal continuation exactly zero."""
    return np.cumsum(np.asarray(rewards, dtype=np.float64)[::-1])[::-1].copy()


def evaluate(
    model: PPO,
    mode: str,
    env_seeds: list[int],
    policy_seeds: list[int],
    critic_records: list[dict] | None = None,
) -> list[dict]:
    env = SupplyChainNonS6Env(lead_time_mean=60)
    if critic_records is not None and mode != "stochastic":
        raise ValueError("The submitted critic targets stochastic actor trajectories only")
    calendar = remaining_returns([0.009 * env._lambda_at_step(t) for t in range(env.episode_length)])
    rows = []
    try:
        for episode, (env_seed, action_seed) in enumerate(zip(env_seeds, policy_seeds, strict=True), 1):
            torch.manual_seed(action_seed)
            obs, _ = env.reset(seed=env_seed)
            totals = dict(demand=0, sold=0, ordered=0, overflow=0, lost_sales=0, inventory_periods=0)
            episode_return = 0.0
            predictions, rewards, phases = [], [], []
            for step in range(1, env.episode_length + 1):
                if critic_records is not None:
                    predictions.append(predict_value(model, obs))
                    phases.append(env._get_lifecycle_phase())
                action = choose_action(model, obs, mode)
                obs, reward, terminated, truncated, info = env.step(action)
                if critic_records is not None:
                    rewards.append(float(reward))
                sold = info["sold"]
                ordered = info["ordered_at_period_end"]
                inventory_end = info["inventory_end"]
                overflow = info["overflow"]
                lost = info["lost_sales"]
                reconstructed = (20 * sold - 2 * ordered - 0.25 * inventory_end - 8 * overflow - 10 * lost) / 2000
                if not math.isfinite(reward) or not math.isclose(reward, reconstructed, rel_tol=1e-12, abs_tol=1e-12):
                    raise RuntimeError(f"{mode} episode {episode} step {step}: reward accounting failed")
                if info["current_demand"] != sold + lost:
                    raise RuntimeError("Demand accounting failed")
                for key, value in dict(
                    demand=info["current_demand"],
                    sold=sold,
                    ordered=ordered,
                    overflow=overflow,
                    lost_sales=lost,
                    inventory_periods=inventory_end,
                ).items():
                    totals[key] += value
                episode_return += reward
                if terminated or truncated:
                    if terminated or step != env.episode_length:
                        raise RuntimeError("Unexpected termination or episode length")
                    break
            else:
                raise RuntimeError("Episode failed to truncate")
            if 500 + totals["ordered"] != totals["sold"] + env.inventory + totals["overflow"] + env._get_in_transit():
                raise RuntimeError("Inventory/order conservation failed")
            if critic_records is not None:
                critic_records.append(
                    dict(
                        episode=episode,
                        predictions=np.asarray(predictions, dtype=np.float64),
                        returns=remaining_returns(rewards),
                        calendar=calendar.copy(),
                        phases=np.asarray(phases, dtype="U16"),
                        terminal_value=predict_value(model, obs),
                    )
                )
            rows.append(
                dict(
                    mode=mode,
                    episode=episode,
                    env_seed=env_seed,
                    policy_seed=action_seed,
                    episode_return=episode_return,
                    steps=step,
                    **totals,
                    service_level=totals["sold"] / totals["demand"] if totals["demand"] else None,
                    mean_inventory=totals["inventory_periods"] / step,
                    final_inventory=env.inventory,
                    final_in_transit=env._get_in_transit(),
                    accounting_ok=True,
                )
            )
            if episode == 1 or episode % 10 == 0 or episode == len(env_seeds):
                print(f"{mode}: {episode}/{len(env_seeds)} episodes, last return={episode_return:.3f}", flush=True)
    finally:
        env.close()
    return rows


def value_errors(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float | int]:
    errors = predictions - targets
    return dict(
        n=int(errors.size),
        mse=float(np.mean(errors**2)),
        rmse=float(np.sqrt(np.mean(errors**2))),
        mae=float(np.mean(np.abs(errors))),
        bias=float(np.mean(errors)),
    )


def summarize_critic(records: list[dict]) -> dict:
    predictions = np.stack([row["predictions"] for row in records])
    targets = np.stack([row["returns"] for row in records])
    calendar = np.stack([row["calendar"] for row in records])
    phases = np.stack([row["phases"] for row in records])
    terminal = np.asarray([row["terminal_value"] for row in records])
    own_squared = (predictions - targets) ** 2
    comparisons = {}
    for name, baseline in dict(zero=np.zeros_like(targets), calendar=calendar).items():
        differences = np.mean(own_squared - (baseline - targets) ** 2, axis=1)
        comparisons[name] = dict(
            errors=value_errors(baseline, targets),
            episode_paired_mse_difference=statistics(differences.tolist()),
        )
    by_phase = {
        str(phase): value_errors(predictions[phases == phase], targets[phases == phase]) for phase in np.unique(phases)
    }
    remaining = np.broadcast_to(np.arange(predictions.shape[1], 0, -1), predictions.shape)
    by_horizon = {}
    for low, high in [(1, 15), (16, 60), (61, 180), (181, 365), (366, 730), (731, 1100)]:
        mask = (remaining >= low) & (remaining <= high)
        if mask.any():
            by_horizon[f"{low}-{high}"] = value_errors(predictions[mask], targets[mask])
    upper_bounds = [item["episode_paired_mse_difference"]["upper95_one_sided"] for item in comparisons.values()]
    nonconstant = bool(np.ptp(predictions) > 1e-6)
    return dict(
        gamma=1.0,
        target="undiscounted finite-horizon Monte Carlo return, including current reward; no bootstrap",
        trajectory_mode="stochastic",
        episodes=len(records),
        errors=value_errors(predictions, targets),
        initial_calibration=dict(
            mean_prediction=float(predictions[:, 0].mean()),
            observed_return=statistics(targets[:, 0].tolist()),
            bias=float(np.mean(predictions[:, 0] - targets[:, 0])),
        ),
        prediction_range=[float(predictions.min()), float(predictions.max())],
        nonconstant=nonconstant,
        terminal=dict(mean=float(terminal.mean()), max_absolute=float(np.abs(terminal).max()), target=0.0),
        baselines=comparisons,
        by_phase=by_phase,
        by_remaining_steps=by_horizon,
        criterion=(
            "nonconstant critic and one-sided 95% upper bound on episode-paired MSE difference <0 against BOTH baselines"
        ),
        criterion_met=nonconstant and all(bound is not None and bound < 0 for bound in upper_bounds),
        inference_note=(
            "Episodes are confidence-interval units. Realized returns include irreducible demand/action/lead-time noise."
        ),
    )


def write_critic_artifacts(records: list[dict], output: Path) -> dict:
    arrays = {name: np.stack([row[name] for row in records]) for name in ["predictions", "returns", "calendar", "phases"]}
    np.savez_compressed(
        output / "critic_trajectories.npz", **arrays, terminal_values=np.asarray([row["terminal_value"] for row in records])
    )
    with (output / "critic_steps.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["episode", "t", "remaining_steps", "phase", "predicted_value", "realized_return", "calendar_baseline"]
        )
        for row in records:
            for t, (value, target, baseline, phase) in enumerate(
                zip(
                    row["predictions"],
                    row["returns"],
                    row["calendar"],
                    row["phases"],
                    strict=True,
                )
            ):
                writer.writerow([row["episode"], t, len(row["returns"]) - t, phase, value, target, baseline])
    return summarize_critic(records)


def record_video(model: PPO, output: Path, steps: int, fps: int, seed: int, deterministic: bool) -> dict:
    """Stream one post-action frame per step, across fresh 1100-step episodes."""
    import imageio.v2 as imageio

    temporary = output.with_name(output.stem + ".partial.mp4")
    streams = np.random.SeedSequence(seed).spawn(2)
    count = math.ceil(steps / 1100)
    env_seeds = [int(x) for x in streams[0].generate_state(count)]
    policy_seeds = [int(x) for x in streams[1].generate_state(count)]
    segments = []
    env = None
    try:
        with imageio.get_writer(
            temporary,
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=None,
            ffmpeg_log_level="error",
        ) as writer:
            global_step = 0
            for episode, (env_seed, action_seed) in enumerate(zip(env_seeds, policy_seeds, strict=True), 1):
                env = SupplyChainNonS6Env(lead_time_mean=60, render_mode="rgb_array")
                torch.manual_seed(action_seed)
                obs, _ = env.reset(seed=env_seed)
                episode_return = 0.0
                start_frame = global_step
                terminated = truncated = False
                while global_step < steps and not (terminated or truncated):
                    mode = "deterministic" if deterministic else "stochastic"
                    action = choose_action(model, obs, mode)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    episode_return += reward
                    frame = env.render()
                    if frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                        raise RuntimeError("Renderer did not return a uint8 RGB frame")
                    writer.append_data(frame)
                    global_step += 1
                    if global_step % 500 == 0 or global_step == steps:
                        print(f"Video: {global_step}/{steps} steps", flush=True)
                segments.append(
                    dict(
                        episode=episode,
                        env_seed=env_seed,
                        policy_seed=action_seed,
                        first_frame=start_frame,
                        frames=global_step - start_frame,
                        episode_return=episode_return,
                        complete=terminated or truncated,
                    )
                )
                env.close()
                env = None
        if global_step != steps:
            raise RuntimeError(f"Recorded {global_step} rather than {steps} steps")
        temporary.replace(output)
    finally:
        if env is not None:
            env.close()
    return dict(
        path=str(output),
        sha256=sha256(output.read_bytes()),
        frames=steps,
        fps=fps,
        duration_seconds=steps / fps,
        mode="deterministic" if deterministic else "stochastic",
        segments=segments,
        included_in_scored_evaluation=False,
    )


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", type=Path, help="Astra's unedited JSON reply (no Markdown fences)")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per scored mode (default: 100)")
    parser.add_argument("--seed", type=int, default=20261103, help="Root evaluation seed")
    parser.add_argument("--evaluate-critic", action="store_true", help="Score V against returns on the primary trajectories")
    parser.add_argument("--prompt", type=Path, help="Prompt to snapshot (default: original actor prompt)")
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are never overwritten")
    parser.add_argument(
        "--also-deterministic",
        action="store_true",
        help="Additionally score --episodes deterministic episodes",
    )
    parser.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video-steps", type=int, default=10000, help="Separate video steps; 0 disables video")
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--video-deterministic", action="store_true", help="Record deterministic rather than sampled actions")
    args = parser.parse_args()
    if args.episodes < 1 or args.video_steps < 0 or args.video_fps < 1 or args.seed < 0:
        parser.error("episodes/fps must be positive; video-steps/seed must be nonnegative")
    return args


def main() -> int:
    args = parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or root / "logs" / "one_shot_supplychain" / timestamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = dict(status="initializing", output=str(output), training_performed=False)
    try:
        raw = args.weights.read_bytes()
        (output / "astra_reply.json").write_bytes(raw)
        source_path = root / "rl_zoo3" / "custom_envs" / "supply_chain_nons6.py"
        source_hash = sha256(source_path.read_bytes())
        report.update(
            input_path=str(args.weights.resolve()),
            input_sha256=sha256(raw),
            script_sha256=sha256(Path(__file__).read_bytes()),
            environment_source_sha256=source_hash,
            versions=dict(
                python=sys.version,
                gymnasium=gym.__version__,
                sb3=sb3.__version__,
                torch=torch.__version__,
                numpy=np.__version__,
            ),
            config=dict(
                env="SupplyChainNonS-v6",
                env_kwargs=dict(lead_time_mean=60),
                episodes=args.episodes,
                seed=args.seed,
                gamma=1.0,
                evaluate_critic=args.evaluate_critic,
            ),
            command=sys.argv,
            protocol_note=(
                "The prompt specifies 1000 episodes; this command defaults to the requested 100. "
                "Seeds are recorded here, not proof of prior preregistration."
            ),
            counterfactual_feedback_diagnostics="not performed; no claim of validated feedback mechanism",
        )
        if source_hash != SOURCE_SHA256:
            raise RuntimeError("Environment source differs from the source supplied to Astra")
        prompt_path = args.prompt or root / "docs" / "experiments" / "one_shot_supplychain_nons6_lead60.txt"
        if prompt_path.exists():
            prompt_bytes = prompt_path.read_bytes()
            (output / "prompt_snapshot.txt").write_bytes(prompt_bytes)
            report["prompt_snapshot_sha256"] = sha256(prompt_bytes)
        state, design = parse_initializer(raw)
        model = make_model(state)
        report["design"] = design
        initial_hash = policy_hash(model)
        report["policy_sha256"] = initial_hash
        report["sigma"] = float(model.policy.log_std.exp().item())
        model.save(output / "frozen_policy.zip")
        streams = np.random.SeedSequence(args.seed).spawn(3)
        env_seeds = [int(x) for x in streams[0].generate_state(args.episodes)]
        policy_seeds = [int(x) for x in streams[1].generate_state(args.episodes)]
        video_seed = int(streams[2].generate_state(1)[0])
        report["seeds"] = dict(environment=env_seeds, policy=policy_seeds, video_root=video_seed)
        report["status"] = "evaluating"
        write_json(output / "report.json", report)
        all_rows = []
        critic_records = [] if args.evaluate_critic else None
        results = {}
        modes = ["stochastic"]
        if args.also_deterministic:
            modes.append("deterministic")
        if args.baselines:
            modes.extend(["never_order", "forecast_only"])
        for mode in modes:
            rows = evaluate(model, mode, env_seeds, policy_seeds, critic_records if mode == "stochastic" else None)
            all_rows.extend(rows)
            values = [row["episode_return"] for row in rows]
            results[mode] = dict(
                returns=statistics(values),
                aggregate_service_level=sum(row["sold"] for row in rows) / sum(row["demand"] for row in rows),
                mean_inventory=float(np.mean([row["mean_inventory"] for row in rows])),
                total_overflow=sum(row["overflow"] for row in rows),
            )
            report["results"] = results
            if mode == "stochastic" and critic_records is not None:
                report["critic"] = write_critic_artifacts(critic_records, output)
            with (output / "episodes.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
                writer.writeheader()
                writer.writerows(all_rows)
            write_json(output / "report.json", report)
            print(f"{mode}: {json.dumps(results[mode]['returns'])}", flush=True)
        primary = results["stochastic"]["returns"]
        lower = primary["lower95_one_sided"]
        report["target"] = dict(
            threshold=400.0,
            criterion="one-sided 95% Student-t lower bound >=400",
            met=lower >= 400 if lower is not None else None,
            interpretation="unvalidated experimental target; not an official solved threshold",
            matches_prompt_episode_count=args.episodes == 1000,
        )
        if args.evaluate_critic:
            report["joint_actor_critic_criterion_met"] = bool(report["target"]["met"] and report["critic"]["criterion_met"])
        if args.baselines:
            primary_rows = [row for row in all_rows if row["mode"] == "stochastic"]
            comparisons = {}
            for mode in ("never_order", "forecast_only"):
                other_rows = [row for row in all_rows if row["mode"] == mode]
                comparisons[mode] = statistics(
                    [
                        own["episode_return"] - other["episode_return"]
                        for own, other in zip(primary_rows, other_rows, strict=True)
                    ]
                )
            report["paired_primary_minus_baseline"] = comparisons
        report["status"] = "evaluation_complete"
        write_json(output / "report.json", report)
        if args.video_steps:
            report["video"] = record_video(
                model,
                output / "policy.mp4",
                args.video_steps,
                args.video_fps,
                video_seed,
                args.video_deterministic,
            )
        final_hash = policy_hash(model)
        report["policy_sha256_after_evaluation_and_video"] = final_hash
        if final_hash != initial_hash:
            raise RuntimeError("Policy parameters changed during evaluation")
        model.get_env().close()
        report["status"] = "complete"
        write_json(output / "report.json", report)
        print(f"Results: {output}")
        print(f"Target met at n={args.episodes}: {report['target']['met']}")
        return 0
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        write_json(output / "report.json", report)
        print(f"Failed: {exc}\nEvidence/report preserved in {output}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
