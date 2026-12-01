"""Record one LunarLander episode with a uniformly random policy."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import gymnasium as gym


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="Target MP4 file")
    parser.add_argument("--seed", type=int, default=0, help="Environment and action-space seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    # RecordVideo writes a generated filename, so record in a temporary folder
    # first and then give the single episode a stable, lecture-friendly name.
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary_directory:
        env = gym.make("LunarLander-v3", render_mode="rgb_array")
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=temporary_directory,
            episode_trigger=lambda episode_id: episode_id == 0,
            name_prefix="random_lunarlander",
        )

        _, _ = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        terminated = truncated = False
        episode_return = 0.0
        episode_steps = 0

        while not (terminated or truncated):
            action = env.action_space.sample()
            _, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            episode_steps += 1

        env.close()

        videos = list(Path(temporary_directory).glob("*.mp4"))
        if len(videos) != 1:
            raise RuntimeError(f"Expected one video, found {len(videos)}")
        videos[0].replace(output)

    print(f"Random episode: return={episode_return:.2f}, steps={episode_steps}")
    print(f"Saved video to {output}")


if __name__ == "__main__":
    main()
