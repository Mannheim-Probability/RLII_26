#!/usr/bin/env bash

# Example: bash scripts/run_ic_ppo_comparison.sh
# Set WANDB_MODE=offline to record runs locally for later sync.
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
N_STEPS_MAX="${N_STEPS_MAX:-1024}"
N_STEPS_MAX_AT_TRANSITIONS="${N_STEPS_MAX_AT_TRANSITIONS:-750000}"
EVAL_FREQ="${EVAL_FREQ:-25000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/logs/ic_ppo_comparison/$(date -u +%Y%m%dT%H%M%SZ)-$$}"
WANDB_ENTITY="${WANDB_ENTITY:-RL2_2026}"
export WANDB_MODE="${WANDB_MODE:-online}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUTPUT_ROOT/matplotlib}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  printf 'Python executable not found: %s\n' "$PYTHON" >&2
  exit 1
fi
mkdir -p "$OUTPUT_ROOT" "$MPLCONFIGDIR"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"
MPLCONFIGDIR="$(cd "$MPLCONFIGDIR" && pwd)"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_ROOT}"
if [[ "$(uname -s)" == Darwin ]]; then
  export WANDB_X_DISABLE_STATS="${WANDB_X_DISABLE_STATS:-true}"
fi
cd "$REPO_ROOT"

pids=()
stop_jobs() {
  local pid
  for pid in "${pids[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait || true
}
trap 'stop_jobs; exit 130' INT
trap 'stop_jobs; exit 143' TERM

failed=0
budget_override=()
if [[ -n "$N_TIMESTEPS" ]]; then
  budget_override=(--n-timesteps "$N_TIMESTEPS")
fi
environments=(MountainCar-v0 LunarLander-v3)
variants=(fixed_size fixed_count exponential_fixed_size exponential_fixed_count 4 32 128 512 1024)
for env in "${environments[@]}"; do
  for variant in "${variants[@]}"; do
    case "$variant" in
      fixed_size|fixed_count|exponential_fixed_size|exponential_fixed_count)
        algo=ic_ppo
        run_variant="$variant"
        params=(n_steps_start:4 "n_steps_max:$N_STEPS_MAX" "minibatch_mode:'${variant#exponential_}'")
        if [[ "$variant" == exponential_* ]]; then
          params+=("n_steps_max_at_transitions:$N_STEPS_MAX_AT_TRANSITIONS")
        fi
        ;;
      *)
        algo=ppo
        run_variant="ppo_ft_gae_n_steps_$variant"
        params=("n_steps:$variant")
        ;;
    esac

    for first_seed in 0 5; do
      pids=()
      run_logs=()
      for ((seed = first_seed; seed < first_seed + 5; seed++)); do
        run_dir="$OUTPUT_ROOT/$env/$run_variant/seed_$seed"
        mkdir -p "$run_dir"
        run_log="$run_dir/train.log"
        printf 'Starting %s %s seed %s. Log: %s\n' "$env" "$run_variant" "$seed" "$run_log"

        "$PYTHON" -u train.py --algo "$algo" --env "$env" --seed "$seed" \
          "${budget_override[@]}" --eval-freq "$EVAL_FREQ" --eval-episodes 10 \
          --device cpu --num-threads 1 --log-folder "$run_dir" \
          --conf-file hyperparams.python.ppo_ft_gae_comparison \
          --track --wandb-entity "$WANDB_ENTITY" --wandb-project-name ic-ppo \
          --wandb-group "$env-$run_variant" --wandb-tags rollout-length-sweep-v1 --wandb-exact-tags \
          --hyperparams "${params[@]}" >"$run_log" 2>&1 &
        pids+=("$!")
        run_logs+=("$run_log")
      done

      for index in "${!pids[@]}"; do
        if ! wait "${pids[$index]}"; then
          printf 'Training failed. See %s\n' "${run_logs[$index]}" >&2
          failed=1
        fi
        unset 'pids[index]'
      done
    done
  done
done

if (( failed )); then
  exit 1
fi
printf 'Completed all %s runs. Results: %s\n' "$(( ${#environments[@]} * ${#variants[@]} * 10 ))" "$OUTPUT_ROOT"
