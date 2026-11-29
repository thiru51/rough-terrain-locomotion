# Status

What actually works, updated per commit, so I don't end up claiming something I haven't run.

**First training runs done (29 Nov 2026, Isaac Lab 3, one training seed).** Measured numbers
live in `docs/results.md` and `results/isaaclab_a1/`; nothing else in the repo is a result.

Legend — **[C]** core locomotion system · **[E]** engineering extension around it

## Completed

Written, reviewed, and covered by passing tests.

| Item | | Notes |
|---|---|---|
| Observation/privileged layout (`tert/envs/obs_spec.py`) | [C] | 48 proprio / 203 privileged / 251 total |
| Causal Transformer (`tert/models/transformer.py`) | [C] | Causality and attention-normalisation asserted in tests |
| Privileged encoder (`tert/models/encoder.py`) | [C] | 187/12/4 head widths |
| Teacher actor-critic (`tert/models/teacher.py`) | [C] | Shape-tested only; never trained |
| Observation normaliser (`tert/data/normalizer.py`) | [C] | Streaming fit; freezes after stage 1 |
| Rolling context window (`tert/data/context.py`) | [C] | Shared by online correction and deployment |
| Windowed dataset (`tert/data/dataset.py`) | [C] | Front-padded to match the context window |
| Rollout collection, both stages (`tert/training/collect.py`) | [C] | Exercised against a stub env only |
| Shared imitation loop (`tert/training/imitation.py`) | [C] | Both passes share one optimiser |
| VecEnv contract (`tert/backends/interface.py`) | [C] | No simulator bound yet |
| Reward terms and composer (`tert/envs/rewards.py`) | [C] | Includes the two smoothness penalties |
| Terrain curriculum (`tert/envs/terrain.py`) | [C] | NumPy heightfield; replaces `isaacgym.terrain_utils` |
| A1 constants (`configs/robot/a1.yaml`) | [C] | Gains, scales, randomisation ranges |
| PPO + rollout storage (`tert/training/ppo.py`) | [C] | GAE, clipped value loss, adaptive-KL lr |
| Teacher training loop (`tert/training/teacher_runner.py`) | [C] | Runs against the stub env only |
| Shared actor-critic base (`tert/models/actor_critic.py`) | [C] | Teacher and baselines differ only in `_features` |
| Latent-estimator baselines (`tert/models/baselines/latent_policy.py`) | [C] | Frozen teacher actor + swappable estimator |
| TCN encoder (`tert/models/baselines/tcn.py`) | [C] | 50-step history |
| PPO / StackedPPO (`tert/models/baselines/stacked.py`) | [C] | Stacking is a stateless obs transform |
| Evaluation metrics (`tert/eval/metrics.py`) | [C] | Masked at each env's first termination |
| Policy runners + rollout (`tert/eval/rollout.py`) | [C] | One loop for four policy interfaces |
| Experiment matrix (`tert/eval/suite.py`) | [C] | Tabulates and saves raw JSON |
| Reference notes (`docs/reference.md`) | [C] | Where every constant came from |
| Attribution ledger (`THIRD_PARTY.md`) | [C] | |
| Rotation utilities (`robotics/transforms/rotations.py`) | [E] | Hamilton quaternions, NumPy, CPU |
| Leg odometry (`robotics/estimation/leg_odometry.py`) | [E] | Slip detection by inter-foot disagreement |
| Error-state EKF (`robotics/estimation/ekf.py`) | [E] | 15-state, Joseph form, chi-squared gating |
| TorchScript export (`tert/deployment/export.py`) | [E] | Normalisation folded into the artifact |
| C++ context buffer (`cpp/.../context_buffer.hpp`) | [E] | Builds and passes standalone, no LibTorch |

## Trained and measured

| Item | | Notes |
|---|---|---|
| Teacher PPO on Isaac Lab A1 rough terrain | [C] | 1,500 iterations x 4096 envs, 37 min; height scan only as privileged input |
| Blind PPO baseline | [C] | Same budget, policy and critic see the 48 proprio dims only |
| TERT offline pass + 8 online-correction rounds | [C] | `scripts/isaaclab_tert.py --stage distill` |
| No-history ablation (context 1) | [C] | Same pipeline |
| Evaluation grid, 6 terrains x 5 levels x 32 robots, 2 eval seeds | [C] | `--stage eval`; `scripts/summarize_results.py` |

## Implemented but unverified

Code exists and imports cleanly, but has not been validated against real physics.

| Item | | Blocker |
|---|---|---|
| C++ PolicyRunner (`cpp/.../policy_runner.cpp`) | [E] | Written; needs LibTorch + CMake to compile, done lab-side |
| Latency benchmark (`cpp/.../benchmark_policy.cpp`) | [E] | Same |

## Partially implemented

| Item | | Missing |
|---|---|---|
| — | | |

## Planned

| Item | | |
|---|---|---|
| GRU baseline + recurrent PPO storage | [C] | Needs sequence minibatches; not started |
| RMA latent-regression training loop | [C] | Models exist; the fit loop does not |
| Ablation configs wiring the suite to trained checkpoints | [C] | Harness exists; nothing to load yet |
| UKF, for comparison against the EKF | [E] | |
| Sensor models: IMU, encoders, contact, depth | [E] | |
| Frame transforms (world/body/sensor/joint) | [E] | |
| PD, trajectory tracking, MPC interface | [E] | |
| Terrain heightmap and traversability perception | [E] | |

| ROS2 nodes, launch files, TF2 | [E] | |
| Marine (AUV/ASV) transfer analysis | [E] | Research note, not code |

## Known environment constraints

- Isaac Gym Preview is Linux-only and login-walled at NVIDIA; the target runtime is
  **WSL2 + Isaac Gym Preview 4** on an RTX 4080 Laptop (12 GB).
- The official stack is Python 3.8 + torch 1.10+cu113. This repo targets Python ≥3.10 and
  torch ≥2.2; divergence is recorded in `THIRD_PARTY.md`.
- Teacher training is the dominant cost: 20,000 PPO iterations × 4096 envs.

## On results

See `docs/results.md`. One training seed: treat differences of a few points as noise.
Not yet run: RMA/TCN and StackedPPO baselines, the attention analysis, any hardware.