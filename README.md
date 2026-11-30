# Rough Terrain Locomotion

A transformer policy that walks a quadruped over slopes, stairs and broken ground using
**proprioception only**: no camera, no lidar, no terrain map at runtime. The robot feels
the ground through its joints and infers what it is standing on from the last 20 control
steps.

Side project, in progress. Trained in Isaac Lab on a Unitree A1 (Nov 2026), over stairs,
boxes, rough ground and slopes, 20 s per run, one training seed:

- **First run (48 inputs, with base velocity):** the distilled transformer survives
  **74.8%** of runs with no terrain sensing, vs **68.0%** for PPO trained blind and
  **87.3%** for the teacher that can see the ground. Online correction is what gets it
  there (61.9% without it). Here the 20-step history did **not** beat a no-history model.
- **Second run (45 inputs, no base linear velocity, which a real A1 cannot measure):**
  history now helps. The transformer survives **76.0%** and walks 8.32 m, vs **71.6%** and
  7.80 m with no history, on both evaluation seeds. Blind PPO survives 78.4% but walks only
  5.95 m, because it stops at the first step instead of climbing.

Details:
[`docs/results.md`](docs/results.md); how it was run: [`docs/isaaclab.md`](docs/isaaclab.md);
what exists: [`docs/status.md`](docs/status.md).

```
sensors → 20-step history → causal transformer → joint targets → PD → 12 motors @ 50 Hz
```

## Why this is hard

A blind quadruped on stairs is a partial observability problem. From a single timestep you
cannot tell a descending step from a compliant surface - both read as "the foot went lower
than expected". You need history, and you need to weigh it selectively: what mattered 300 ms
ago depends on where you are in the gait cycle.

That's a sequence modelling problem, which is why there's a transformer in here rather than
the usual MLP.

## How it works

Training happens in simulation, where you can cheat. A **teacher** policy is given
information the real robot will never have - a 17×11 height map around its body, per-foot
contact forces, and the true friction, mass and actuator gains. It compresses that into a
12-dim latent and learns to walk with PPO. This is easy, because it can see.

The **deployable policy** never gets any of that. It's a causal transformer over interleaved
observation-action tokens that predicts what the teacher would have done, given only the
recent proprioceptive history.

Training it happens in two passes:

1. **Offline** - the teacher drives, and the transformer learns to copy it.
2. **Online correction** - the transformer drives while the teacher labels every state it
   actually reaches.

The second pass is the one that matters. A policy trained only on the teacher's trajectories
has never seen its own mistakes, so the moment it drifts even slightly it's off-distribution
and compounds the error. Letting it drive and asking the teacher "what should I have done
here?" is what fixes that.

The usual approach instead trains a student to *estimate the teacher's latent* from history,
then feeds that to the teacher's frozen actor. I implemented that too, as a baseline - it's
brittle for a structural reason: the actor is downstream of the estimate and can't recover
from a bad one. Predicting the action end-to-end removes that bottleneck entirely.

## What's in here

```
tert/
  envs/        observation layout, reward terms, terrain curriculum
  models/      transformer, teacher, privileged encoder
    baselines/ TCN latent-estimator, stacked-history MLP
  training/    PPO, rollout collection, the two-pass imitation loop
  data/        rolling context window, normaliser, windowed dataset
  backends/    simulator interface (Isaac Lab driver lives in scripts/)
  eval/        metrics and ablations
robotics/      state estimation, control, transforms   [planned]
cpp/           TorchScript inference runner            [planned]
ros2_ws/       nodes, launch, TF2                      [planned]
```

Some design notes worth reading if you're poking around:

- **`tert/data/context.py`** - the rolling window is shared by training and deployment, so
  the sequence the policy sees on hardware is built by the same code that made its training
  inputs. It clears history per-environment on termination; carrying it across a reset means
  conditioning on a discontinuity that never happens on a real robot.
- **`tert/data/normalizer.py`** - observation statistics freeze after the first pass.
  Refitting during online correction would rescale inputs underneath an already-trained
  policy.
- **`tert/training/ppo.py`** - bootstraps value back into reward on timeout. Skip it and a
  truncated episode is indistinguishable from a fall, so the policy learns to avoid the time
  limit by terminating early. Nothing crashes; you just get a worse robot.
- **`tert/envs/terrain.py`** - terrain generation is plain NumPy heightfields rather than
  simulator calls, so it runs and tests anywhere.

## Setup

Everything except the simulator is plain PyTorch and NumPy, and runs anywhere:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

I write this on a Windows laptop and run it on a Linux workstation with a real GPU, so
nothing hard-codes a device or a path - modules take `device` and default to
`tert.device.default_device()`, which picks CUDA when it's there. The repo normalises to
LF via `.gitattributes`, so a clone on either OS is clean.

Training additionally needs Isaac Lab 3 on a Linux machine with an NVIDIA GPU. The run
script is `scripts/run_isaaclab.sh`, and the steps are in [`docs/isaaclab.md`](docs/isaaclab.md).
None of the code under `tert/` depends on it being installed.

## Status

101 tests pass. Training runs on Isaac Lab 3 (`scripts/run_isaaclab.sh`); the Isaac Gym
backend from the original plan was never built. Two runs so far (with and without base
linear velocity), one training seed each; results and their limits are in
[`docs/results.md`](docs/results.md).

## Where it's going

- Three training seeds per setting, and longer distillation
- EKF/UKF base-state estimation from IMU and encoders
- C++ inference node and ROS2 integration
- Sensor dropout and degradation during training
- Whether any of this transfers to underwater vehicles, where the partial-observability
  structure is similar but contact dynamics - the thing driving the gait-periodic attention
  pattern - simply don't exist

## Credits

The method is Terrain Transformer, from [Lai et al., ICRA
2023](https://arxiv.org/abs/2212.07740). This is my own implementation of it; the
simulation environment builds on
[legged_gym](https://github.com/leggedrobotics/legged_gym) (BSD-3-Clause). Full attribution
and licensing in [`THIRD_PARTY.md`](THIRD_PARTY.md).

MIT licensed - see [`LICENSE`](LICENSE).
