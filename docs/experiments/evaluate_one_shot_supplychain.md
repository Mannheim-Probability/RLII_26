Save Astra's entire JSON reply as `astra_weights.json` in the repository root,
without Markdown fences. The format must be
`sb3-supplychain-nons6-lead60-sparse-v1`, including all 13 tensors and `log_std`.
The LunarLander example has incompatible dimensions and is deliberately rejected.

From the repository root, run:

```sh
.venv/bin/python -m scripts.evaluate_one_shot_supplychain astra_weights.json
```

Defaults:

- 100 full episodes with sampled PPO actions, `lead_time_mean=60`, CPU float32.
- 100 episodes each for the never-order and forecast-only baselines, on the same
  environment seed list. Baselines do not modify or train the policy.
- A separate MP4 covering exactly 10,000 environment steps with sampled actions,
  one post-action frame per step. Episodes reset at 1,100 steps. At 30 fps, the
  video is about 5 minutes 33 seconds long, spanning nine complete episodes and
  100 steps of a tenth. Video returns are excluded from scored evaluation.
- A new timestamped directory beneath `logs/one_shot_supplychain/`.

To choose the output location and also score deterministic inference:

```sh
.venv/bin/python -m scripts.evaluate_one_shot_supplychain astra_weights.json \
  --output logs/astra_supplychain_first_attempt --also-deterministic
```

The output directory must not exist. The script preserves:

- `astra_reply.json`: byte-for-byte original response.
- `frozen_policy.zip`: an ordinary SB3 PPO checkpoint, usable with `PPO.load`.
- `episodes.csv`: seeds, returns, service levels, inventory, ordering, overflow,
  terminal pipeline and accounting checks for every scored episode.
- `report.json`: versions, hashes, configuration, seeds, statistics, confidence
  intervals, target decision, paired baseline differences and video metadata.
- `prompt_snapshot.txt`: the current local prompt for provenance; this is not
  proof that this exact file was sent to Astra.
- `policy.mp4`: the rendered policy, if encoding succeeds. Failed recordings may
  leave `policy.partial.mp4`; the report preserves completed evaluation results
  and records the failure. The command exits nonzero on invalid input or errors.

No learning, parameter repair, normalization updates, custom observation features,
or action overrides are used. Every parameter is replaced from the JSON, then
frozen. Hashes verify that parameters remain unchanged after evaluation/video.
The supplied environment source hash must match the prompt snapshot's original
implementation. All tensor shapes and feature order are checked against SB3.

The report gives both a two-sided 95% interval and the prompt's one-sided 95%
Student-t lower bound. Its target decision uses the latter against 400. This
threshold remains uncalibrated. The requested 100 episodes are a shorter check
than the prompt's 1,000-episode protocol; use `--episodes 1000` for that count.
Identical environment seeds do not force identical demand trajectories between
policies because positive orders also consume the environment RNG. Reported
baseline differences pair episodes by seed, not by identical realized demand.
Counterfactual feedback diagnostics are not implemented or claimed by this script.

For a new actor-critic response, add `--evaluate-critic` and select its prompt:

```sh
.venv/bin/python -m scripts.evaluate_one_shot_supplychain \
  docs/experiments/astra_supplychain_nons6_lead60_actor_critic.json \
  --evaluate-critic --also-deterministic \
  --prompt docs/experiments/one_shot_supplychain_nons6_lead60_actor_critic.txt
```

The critic is evaluated on the primary stochastic trajectories with `gamma=1`.
Each prediction is taken before the action; its target includes the current
reward and all remaining rewards through step 1099. Terminal continuation is
zero, with no critic bootstrap. Additional forward passes do not consume action
RNG draws. Actor and critic parameters remain frozen.

The report includes RMSE, MAE, bias, initial-value calibration, terminal error,
phase/horizon breakdowns, and comparison to zero and the fixed calendar-margin
baseline. Confidence intervals use one mean squared-error difference per episode,
rather than treating correlated timesteps as independent samples. The critic
criterion requires both upper confidence bounds to be negative and nonconstant
predictions. The 100-episode count still differs from the prompt's 1000 episodes.
Detailed predictions/returns are saved in `critic_steps.csv` and
`critic_trajectories.npz` (load with NumPy, `allow_pickle=False`).

Other useful options:

```sh
# Score only the stochastic policy, without a video or baseline runs.
.venv/bin/python -m scripts.evaluate_one_shot_supplychain astra_weights.json \
  --video-steps 0 --no-baselines

# Record deterministic actions while keeping the primary score stochastic.
.venv/bin/python -m scripts.evaluate_one_shot_supplychain astra_weights.json \
  --video-deterministic --video-fps 60
```

Video uses the existing Pygame renderer and streams frames through ImageIO/FFmpeg,
so 10,000 frames are not held in memory. The current project environment already
contains Pygame, ImageIO, imageio-ffmpeg and SciPy. It opens no display window.
Dependency failures preserve the scored results in `report.json`.
