"""Label and concatenate videos produced by rl_zoo3.record_video."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from moviepy.editor import CompositeVideoClip, ImageClip, VideoFileClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def video_sort_key(path: Path) -> tuple[int, int]:
    if path.name == "random_lunarlander.mp4":
        return -1, 0
    checkpoint = re.match(r"checkpoint-(\d+)-", path.name)
    if checkpoint:
        return 0, int(checkpoint.group(1))
    if path.name.startswith("final-model-"):
        return 1, 0
    if path.name.startswith("best-model-"):
        return 2, 0
    return 3, 0


def video_label(path: Path) -> str:
    if path.name == "random_lunarlander.mp4":
        return "Start: random policy"
    checkpoint = re.match(r"checkpoint-(\d+)-", path.name)
    if checkpoint:
        return f"Checkpoint: {int(checkpoint.group(1)):,} steps"
    if path.name.startswith("final-model-"):
        return "Final model"
    if path.name.startswith("best-model-"):
        return "Best model"
    return path.stem


def label_image(text: str, width: int) -> np.ndarray:
    font = ImageFont.load_default(size=24)
    temporary_image = Image.new("RGBA", (width, 60), (0, 0, 0, 0))
    draw = ImageDraw.Draw(temporary_image)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_width = right - left
    text_height = bottom - top
    x = (width - text_width) // 2
    y = (60 - text_height) // 2
    draw.rounded_rectangle(
        (x - 10, y - 6, x + text_width + 10, y + text_height + 6),
        radius=6,
        fill=(0, 0, 0, 170),
    )
    draw.text((x, y), text, font=font, fill="white")
    return np.asarray(temporary_image)


def main() -> None:
    args = parse_args()
    input_folder = args.input_folder.resolve()
    output = args.output.resolve()

    videos = [
        path
        for path in input_folder.glob("*.mp4")
        if (path.name == "random_lunarlander.mp4" or path.name.startswith(("checkpoint-", "final-model-", "best-model-")))
        and not path.name.endswith("_with_text.mp4")
    ]
    videos.sort(key=video_sort_key)
    if not videos:
        raise RuntimeError(f"No Zoo videos found in {input_folder}")

    clips = []
    source_clips = []
    try:
        for video in videos:
            source = VideoFileClip(str(video))
            source_clips.append(source)
            label = ImageClip(label_image(video_label(video), source.w)).set_duration(source.duration).set_position((0, 12))
            clips.append(CompositeVideoClip([source, label]))

        montage = concatenate_videoclips(clips, method="compose")
        output.parent.mkdir(parents=True, exist_ok=True)
        montage.write_videofile(str(output), codec="libx264", audio=False, logger="bar")
        montage.close()
    finally:
        for clip in clips:
            clip.close()
        for source in source_clips:
            source.close()

    print(f"Saved montage to {output}")


if __name__ == "__main__":
    main()
