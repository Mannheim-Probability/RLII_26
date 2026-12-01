#!/usr/bin/env bash

# Create three lecture videos from the completed PPO LunarLander run:
#   1. one episode with a random policy,
#   2. the best trained PPO model,
#   3. a montage of all checkpoints, the final model, and the best model.
#
# Usage (from the repository root):
#   course/lecture_01/scripts/create_lunarlander_videos.sh
#
# Optional overrides:
#   RUN_FOLDER=logs/another_run EXP_ID=2 VIDEO_LENGTH=400 \
#     course/lecture_01/scripts/create_lunarlander_videos.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
RUN_FOLDER="${RUN_FOLDER:-$REPO_ROOT/logs/test_run_for_videos}"
EXP_ID="${EXP_ID:-1}"
VIDEO_LENGTH="${VIDEO_LENGTH:-500}"
VIDEO_ROOT="${VIDEO_ROOT:-$REPO_ROOT/course/lecture_01/videos/generated}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Python not found at: $PYTHON" >&2
  echo "Run 'uv sync --locked --all-extras' or set PYTHON explicitly." >&2
  exit 1
fi

# The upstream record_training module starts record_video via the literal
# command "python". Put the selected environment first for that subprocess.
export PATH="$(dirname "$PYTHON"):$PATH"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_ROOT/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

MODEL_DIR="$RUN_FOLDER/ppo/LunarLander-v3_$EXP_ID"
if [[ ! -f "$MODEL_DIR/best_model.zip" ]]; then
  echo "Best model not found at: $MODEL_DIR/best_model.zip" >&2
  echo "Wait for evaluation to save a best model, or correct RUN_FOLDER/EXP_ID." >&2
  exit 1
fi

mkdir -p "$VIDEO_ROOT/trained_raw"

echo "Recording random policy..."
"$PYTHON" "$SCRIPT_DIR/record_random_lunarlander.py" \
  --seed 0 \
  --output "$VIDEO_ROOT/random_lunarlander.mp4"

echo "Recording the best trained PPO model..."
cd "$REPO_ROOT"
"$PYTHON" -m rl_zoo3.record_video \
  --algo ppo \
  --env LunarLander-v3 \
  --folder "$RUN_FOLDER" \
  --exp-id "$EXP_ID" \
  --load-best \
  --n-timesteps "$VIDEO_LENGTH" \
  --seed 0 \
  --deterministic \
  --no-render \
  --output-folder "$VIDEO_ROOT/trained_raw"

BEST_VIDEO="$(find "$VIDEO_ROOT/trained_raw" -maxdepth 1 -type f -name 'best-model*.mp4' -print -quit)"
if [[ -z "$BEST_VIDEO" ]]; then
  echo "The Zoo recorder did not create the expected best-model video." >&2
  exit 1
fi
cp "$BEST_VIDEO" "$VIDEO_ROOT/trained_lunarlander.mp4"

echo "Recording checkpoint montage..."
PROGRESS_FOLDER="$VIDEO_ROOT/training_progress"
mkdir -p "$PROGRESS_FOLDER"
cp "$VIDEO_ROOT/random_lunarlander.mp4" "$PROGRESS_FOLDER/random_lunarlander.mp4"

"$PYTHON" -m rl_zoo3.record_video \
  --algo ppo --env LunarLander-v3 --folder "$RUN_FOLDER" --exp-id "$EXP_ID" \
  --n-timesteps "$VIDEO_LENGTH" --seed 0 --deterministic --no-render \
  --output-folder "$PROGRESS_FOLDER"

"$PYTHON" -m rl_zoo3.record_video \
  --algo ppo --env LunarLander-v3 --folder "$RUN_FOLDER" --exp-id "$EXP_ID" \
  --load-best --n-timesteps "$VIDEO_LENGTH" --seed 0 --deterministic --no-render \
  --output-folder "$PROGRESS_FOLDER"

for CHECKPOINT_FILE in "$MODEL_DIR"/rl_model_*_steps.zip; do
  CHECKPOINT_NAME="$(basename "$CHECKPOINT_FILE")"
  CHECKPOINT_STEPS="${CHECKPOINT_NAME#rl_model_}"
  CHECKPOINT_STEPS="${CHECKPOINT_STEPS%_steps.zip}"

  "$PYTHON" -m rl_zoo3.record_video \
    --algo ppo --env LunarLander-v3 --folder "$RUN_FOLDER" --exp-id "$EXP_ID" \
    --load-checkpoint "$CHECKPOINT_STEPS" \
    --n-timesteps "$VIDEO_LENGTH" --seed 0 --deterministic --no-render \
    --output-folder "$PROGRESS_FOLDER"
done

"$PYTHON" "$SCRIPT_DIR/create_training_montage.py" \
  --input-folder "$PROGRESS_FOLDER" \
  --output "$PROGRESS_FOLDER/training.mp4"

echo
echo "Videos created in: $VIDEO_ROOT"
echo "  random_lunarlander.mp4"
echo "  trained_lunarlander.mp4"
echo "  training_progress/training.mp4"
