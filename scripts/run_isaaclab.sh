#!/usr/bin/env bash
# Full pipeline on Isaac Lab 3 + a binary Isaac Sim 6 install.
#   ISAACLAB=~/IsaacLab ISAACSIM=~/isaacsim ./scripts/run_isaaclab.sh <stage>
# stages: teacher | blind | distill | eval
set -euo pipefail
ISAACLAB=${ISAACLAB:-$HOME/IsaacLab}
ISAACSIM=${ISAACSIM:-$HOME/isaacsim}
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$REPO/results/isaaclab_a1}
TASK=Isaac-Velocity-Rough-Unitree-A1-v0

export ISAAC_PATH=$ISAACSIM CARB_APP_PATH=$ISAACSIM/kit EXP_PATH=$ISAACSIM/apps RESOURCE_NAME=IsaacSim
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-} PYTHONPATH=${PYTHONPATH:-}
# shellcheck disable=SC1091
source "$ISAACSIM/setup_python_env.sh"
PY=$ISAACLAB/env_isaaclab/bin/python
cd "$ISAACLAB"
latest() { ls -d logs/rsl_rl/unitree_a1_rough/*_"$1" | tail -1; }

case "$1" in
  teacher)  # privileged: proprioception + 17x11 height scan
    $PY scripts/reinforcement_learning/rsl_rl/train.py --task $TASK --headless \
      --num_envs 4096 --max_iterations 1500 --run_name teacher --seed 1 ;;
  blind)    # PPO baseline that only ever sees the 48 proprioceptive dims
    $PY scripts/reinforcement_learning/rsl_rl/train.py --task $TASK --headless \
      --num_envs 4096 --max_iterations 1500 --run_name blind --seed 1 \
      env.observations.policy.height_scan=null ;;
  distill)
    $PY "$REPO/scripts/isaaclab_tert.py" --stage distill --headless \
      --teacher "$(latest teacher)/model_1499.pt" --out "$OUT" "${@:2}" ;;
  eval)
    BLIND=$(ls "$(latest blind)"/model_1499.pt 2>/dev/null || true)
    $PY "$REPO/scripts/isaaclab_tert.py" --stage eval --headless \
      --teacher "$(latest teacher)/model_1499.pt" ${BLIND:+--blind_ppo "$BLIND"} --out "$OUT" "${@:2}" ;;
  *) echo "unknown stage $1"; exit 1 ;;
esac
