#!/usr/bin/env bash

# Run PPO on LunarLander-v3 for two GAE lambda values and five seeds.
# All settings except gae_lambda and seed come from hyperparams/ppo.yml.
#
# Usage (from the repository root):
#   course/lecture_01/scripts/run_ppo_gae_comparison.sh
#
# A shorter test can be started with:
#   N_TIMESTEPS=32768 course/lecture_01/scripts/run_ppo_gae_comparison.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
N_TIMESTEPS="${N_TIMESTEPS:-1000000}"
EVAL_FREQ="${EVAL_FREQ:-50000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/logs/lecture_01/ppo_lunarlander_gae_comparison}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Python not found at: $PYTHON" >&2
  echo "Run 'uv sync --locked --all-extras' or set PYTHON explicitly." >&2
  exit 1
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_ROOT/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

cd "$REPO_ROOT"

# 0.95 is Stable-Baselines3's generic PPO default. 0.98 is the tuned default
# for LunarLander-v3 in this repository's hyperparams/ppo.yml.
for GAE_LAMBDA in 0.95 0.98; do
  LAMBDA_LABEL="${GAE_LAMBDA/./_}"

  for SEED in 0 1 2 3 4; do
    RUN_FOLDER="$OUTPUT_ROOT/gae_$LAMBDA_LABEL/seed_$SEED"

    echo
    echo "=== PPO LunarLander-v3 | gae_lambda=$GAE_LAMBDA | seed=$SEED ==="
    "$PYTHON" train.py \
      --algo ppo \
      --env LunarLander-v3 \
      --n-timesteps "$N_TIMESTEPS" \
      --seed "$SEED" \
      --device cpu \
      --eval-freq "$EVAL_FREQ" \
      --eval-episodes 10 \
      --n-eval-envs 1 \
      --hyperparams "gae_lambda:$GAE_LAMBDA" \
      --progress \
      -f "$RUN_FOLDER"
  done
done

echo
echo "All ten runs finished. Results: $OUTPUT_ROOT"
