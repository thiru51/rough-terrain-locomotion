# Running TERT on Isaac Lab

The original TERT release runs on Isaac Gym Preview + legged_gym. Isaac Gym is
login-walled and unmaintained, so the first real training runs here use
**Isaac Lab 3.0 (Isaac Sim 6.0)** instead, on the same robot (Unitree A1) and
the same kind of terrain curriculum.

## Pipeline

```
teacher (PPO, sees proprio 48 + height scan 187)
   │  drives 2048 robots x 1000 steps            ──► offline dataset (2.0 M steps)
   ▼
TERT (causal transformer, sees proprio 48 only, 20-step window)
   │  fit to the teacher's actions (masked MSE)
   ▼
online correction x 8 rounds: TERT drives, the teacher labels the states TERT reaches,
   the new data is added to the pool and TERT is refitted (DAgger)
   ▼
evaluation grid: 6 terrain types x 5 difficulty levels x 32 robots, 20 s each
```

| Stage | Command | Time on an RTX 4080 Laptop |
|---|---|---|
| Teacher | `./scripts/run_isaaclab.sh teacher` | 37 min (1500 PPO iterations x 4096 envs) |
| Distillation | `./scripts/run_isaaclab.sh distill` | ~1 h for both variants |
| Blind PPO baseline | `./scripts/run_isaaclab.sh blind` | ~38 min |
| Evaluation | `./scripts/run_isaaclab.sh eval` | ~10 min |
| Tables and plots | `python scripts/summarize_results.py results/isaaclab_a1` | seconds |

`scripts/isaaclab_tert.py` holds the distillation and evaluation; it reuses the
repo's `TerrainTransformer`, `ContextWindow`, `ObservationNormalizer` and
`masked_action_loss` unchanged, so the code that ran in simulation is the code
the tests cover.

## What maps to what

| Paper / repo | Isaac Lab run |
|---|---|
| A1, 50 Hz policy, PD at 200 Hz | `Isaac-Velocity-Rough-Unitree-A1-v0`: decimation 4 at 5 ms, action scale 0.25 |
| Proprioception, 48 dims | first 48 dims of the policy observation, same order (lin vel, ang vel, gravity, command, joint pos, joint vel, last action) |
| Privileged info: 17 x 11 height map (187) + contact forces (12) + env params (4) | 17 x 11 height scan only (187). Contact forces and env params are **not** given to this teacher |
| Teacher PPO: [512, 256, 128] ELU, clip 0.2, 5 epochs, 4 minibatches, adaptive KL 0.01, γ 0.99, λ 0.95, 24 steps/env, 4096 envs | identical, but **1,500** iterations instead of 20,000 |
| Teacher encoder to a 12-dim latent | none: Isaac Lab's teacher is one MLP over 235 dims |
| Terrain: slopes, rough slopes, stairs up/down, discrete | Isaac Lab rough mix: stairs up/down, boxes, random rough, slope up/down, 10 levels x 20 columns, game-style curriculum |
| Commands: fixed 0.4 m/s forward | trained on random (vx, vy, heading) commands; evaluated at a fixed 0.6 m/s forward |
| TERT: 3 blocks, d=256, 1 head, T=20, post-LN | identical |
| Offline pass: AdamW 1e-4, batch 64, 200k updates | AdamW 3e-4, batch 512, 20k updates (about 10M windows seen vs 12.8M) |
| Online correction: 10 iterations x 2048 envs | 8 rounds x 2048 envs x 500 steps, refit 2,500 updates each at lr 1.5e-4 |
| Baselines | blind PPO (MLP on the 48 dims, trained with PPO from scratch) and a **no-history** TERT (context 1, same distillation) |

## Setup notes for this machine

- Isaac Sim is the binary install at `~/isaacsim`, which has no `setup_conda_env.sh`;
  `run_isaaclab.sh` exports `ISAAC_PATH`, `CARB_APP_PATH`, `EXP_PATH` and sources
  `setup_python_env.sh` instead.
- `rsl-rl-lib==5.0.1` was not installed in `env_isaaclab`. Installing it with plain
  pip pulled torch 2.15 + CUDA 13 over Isaac Lab's torch 2.10+cu128. Fixed by
  reinstalling `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128`,
  `tensordict==0.11.0`, `typing_extensions==4.12.2`, and force-reinstalling the
  `nvidia-*-cu12` wheels. Pin torch when installing anything into that env.
