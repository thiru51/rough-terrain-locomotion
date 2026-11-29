"""Isaac Lab driver: distil a privileged teacher into TERT, then evaluate.

Run from the Isaac Lab checkout, with Isaac Sim's environment sourced:

    ./scripts/... see docs/isaaclab.md

Stages (one Isaac Sim process each, because Kit cannot be relaunched in-process):

    distill  record the teacher, fit TERT offline, then online-correction rounds
             (TERT drives, the teacher labels the states TERT actually reaches)
    eval     every policy on a fixed grid of terrain types x difficulty levels

The teacher is Isaac Lab's rough-terrain A1 policy trained with PPO: proprioception
(48) plus a 17 x 11 height scan (187). The deployable policies see only the 48.
"""

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

parser = argparse.ArgumentParser(description="TERT distillation and evaluation in Isaac Lab.")
parser.add_argument("--stage", choices=["distill", "eval"], required=True)
parser.add_argument("--task", default="Isaac-Velocity-Rough-Unitree-A1-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--teacher", required=True, help="teacher checkpoint (rsl_rl model_*.pt)")
parser.add_argument("--blind_ppo", default=None, help="proprio-only PPO checkpoint, eval only")
parser.add_argument("--out", required=True, help="output directory for checkpoints and metrics")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--seed", type=int, default=0)
# distillation budget
parser.add_argument("--offline_steps", type=int, default=1000)
parser.add_argument("--offline_updates", type=int, default=20000)
parser.add_argument("--oc_iters", type=int, default=8)
parser.add_argument("--oc_steps", type=int, default=500)
parser.add_argument("--oc_updates", type=int, default=2500)
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--variants", default="tert,nohist")
# evaluation grid
parser.add_argument("--eval_levels", type=int, default=5)
parser.add_argument("--eval_per_cell", type=int, default=32)
parser.add_argument("--eval_steps", type=int, default=1000)
parser.add_argument("--eval_speed", type=float, default=0.6)

from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli  # noqa: E402

add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + remaining_args

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

from tert.data import ContextWindow, ObservationNormalizer  # noqa: E402
from tert.envs.obs_spec import A1  # noqa: E402
from tert.models import TerrainTransformer, TransformerConfig  # noqa: E402
from tert.training.imitation import masked_action_loss  # noqa: E402

PROPRIO = A1.proprio_dim  # 48, the leading block of Isaac Lab's policy observation
ACT = A1.num_actions  # 12
VARIANT_CONTEXT = {"tert": 20, "nohist": 1}


def log(msg):
    print(f"[tert {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- policies


def load_mlp_actor(path, device):
    """Rebuild an rsl_rl MLP actor (Linear/ELU stack) from its checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    weights = sorted(
        (int(k.split(".")[1]), k) for k in state if k.startswith("mlp.") and k.endswith(".weight")
    )
    layers = []
    for i, (_, key) in enumerate(weights):
        out_dim, in_dim = state[key].shape
        layers.append(nn.Linear(in_dim, out_dim))
        if i < len(weights) - 1:
            layers.append(nn.ELU())
    mlp = nn.Sequential(*layers)
    mlp.load_state_dict({k[len("mlp."):]: v for k, v in state.items() if k.startswith("mlp.")})
    mlp.eval().to(device)
    return mlp, state[weights[0][1]].shape[1]  # input width


class MLPRunner:
    """Stateless policy over a fixed slice of the observation."""

    def __init__(self, mlp, in_dim):
        self.mlp, self.in_dim = mlp, in_dim

    def reset(self, env_ids=None):
        pass

    @torch.no_grad()
    def act(self, obs):
        return self.mlp(obs[:, : self.in_dim])


class TertRunner:
    def __init__(self, model, normalizer, num_envs, device):
        self.model, self.normalizer = model.eval(), normalizer
        self.ctx = ContextWindow(num_envs, PROPRIO, ACT, model.cfg.context_len, device)

    def reset(self, env_ids=None):
        self.ctx.reset(env_ids)

    @torch.no_grad()
    def act(self, obs):
        return self.ctx.act(self.model, self.normalizer(obs[:, :PROPRIO]))


# --------------------------------------------------------------------------- data


class Chunk:
    """One rollout, stored time-major: obs (T,N,48) fp16, actions, labels, episode step."""

    def __init__(self, T, N, device):
        self.obs = torch.zeros(T, N, PROPRIO, dtype=torch.float16, device=device)
        self.actions = torch.zeros(T, N, ACT, dtype=torch.float16, device=device)
        self.labels = torch.zeros(T, N, ACT, dtype=torch.float16, device=device)
        self.ep_step = torch.zeros(T, N, dtype=torch.long, device=device)

    @property
    def size(self):
        return self.obs.shape[0] * self.obs.shape[1]


class WindowSampler:
    """Vectorised windows over chunks, front-padded exactly like the live ContextWindow."""

    def __init__(self, chunks, context_len, normalizer, device):
        self.chunks, self.K, self.norm, self.device = chunks, context_len, normalizer, device
        self.back = torch.arange(context_len - 1, -1, -1, device=device)

    def sample(self, batch_size):
        weights = torch.tensor([float(c.size) for c in self.chunks], device=self.device)
        which = torch.multinomial(weights, batch_size, replacement=True)
        parts = []
        for ci, chunk in enumerate(self.chunks):
            n_b = int((which == ci).sum())
            if n_b:
                parts.append(self._from_chunk(chunk, n_b))
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def _from_chunk(self, c, B):
        T, N = c.obs.shape[:2]
        n = torch.randint(0, N, (B,), device=self.device)
        te = torch.randint(0, T, (B,), device=self.device)
        ts = te[:, None] - self.back[None]  # (B, K)
        valid = ts >= (te - c.ep_step[te, n])[:, None]  # same episode as the window end
        tsc = ts.clamp_min(0)
        nn_ = n[:, None].expand_as(tsc)
        m = valid.unsqueeze(-1).float()
        return {
            "obs": self.norm(c.obs[tsc, nn_].float()) * m,
            "actions": c.actions[tsc, nn_].float() * m,
            "teacher_actions": c.labels[tsc, nn_].float() * m,
            "timesteps": c.ep_step[tsc, nn_] * valid,
            "mask": valid.float(),
        }


@torch.no_grad()
def rollout(env, actor, teacher, num_steps, record=True):
    """Drive `actor`, label every visited state with `teacher`. Returns (chunk, stats)."""
    N, device = env.num_envs, env.unwrapped.device
    chunk = Chunk(num_steps, N, device) if record else None
    obs = env.get_observations()["policy"]
    actor.reset()
    ep_step = torch.zeros(N, dtype=torch.long, device=device)
    falls, timeouts, reward_sum = 0, 0, 0.0
    for t in range(num_steps):
        action = actor.act(obs)
        if record:
            chunk.obs[t] = obs[:, :PROPRIO]
            chunk.actions[t] = action
            chunk.labels[t] = teacher.act(obs)
            chunk.ep_step[t] = ep_step
        obs_td, rew, dones, extras = env.step(action)
        obs = obs_td["policy"]
        dones = dones.bool()
        tout = extras.get("time_outs", torch.zeros_like(dones)).bool()
        falls += int((dones & ~tout).sum())
        timeouts += int((dones & tout).sum())
        reward_sum += float(rew.sum())
        done_ids = dones.nonzero(as_tuple=False).flatten()
        actor.reset(done_ids)
        ep_step = torch.where(dones, torch.zeros_like(ep_step), ep_step + 1)
    env_seconds = num_steps * N * env.unwrapped.step_dt
    stats = {
        "falls_per_robot_minute": falls / (env_seconds / 60.0),
        "mean_step_reward": reward_sum / (num_steps * N),
        "falls": falls,
        "timeouts": timeouts,
    }
    return chunk, stats


def fit(model, sampler, updates, lr, batch_size, device, warmup=1000, tag=""):
    model.train().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, 1.0))
    history, running = [], None
    for u in range(updates):
        b = sampler.sample(batch_size)
        pred = model(b["timesteps"], b["obs"], b["actions"])
        loss = masked_action_loss(pred, b["teacher_actions"], b["mask"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
        opt.step()
        sched.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if (u + 1) % 500 == 0 or u == updates - 1:
            history.append({"update": u + 1, "loss": running})
            log(f"{tag} update {u + 1}/{updates} loss {running:.5f}")
    model.eval()
    return history


def save_model(path, model, normalizer, extra=None):
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": dataclasses.asdict(model.cfg),
            "normalizer": normalizer.state_dict(),
            **(extra or {}),
        },
        path,
    )


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = TerrainTransformer(TransformerConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    norm = ObservationNormalizer.from_state_dict(ck["normalizer"], device=device)
    return model.eval().to(device), norm


# --------------------------------------------------------------------------- stages


def stage_distill(env, out, device):
    teacher = MLPRunner(*load_mlp_actor(args_cli.teacher, device))
    log(f"teacher input dim {teacher.in_dim}")

    log(f"offline collection: teacher drives {args_cli.offline_steps} steps x {env.num_envs} envs")
    offline, tstats = rollout(env, teacher, teacher, args_cli.offline_steps)
    log(f"teacher rollout stats {tstats}")

    normalizer = ObservationNormalizer(PROPRIO, device=device)
    normalizer.update(offline.obs.reshape(-1, PROPRIO).float())
    normalizer.freeze()

    report = {"teacher_rollout": tstats, "variants": {}}
    for variant in args_cli.variants.split(","):
        K = VARIANT_CONTEXT[variant]
        torch.manual_seed(args_cli.seed)
        model = TerrainTransformer(TransformerConfig(obs_dim=PROPRIO, act_dim=ACT, context_len=K)).to(device)
        log(f"[{variant}] params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M, context {K}")

        chunks = [offline]
        hist = fit(
            model, WindowSampler(chunks, K, normalizer, device), args_cli.offline_updates,
            args_cli.lr, args_cli.batch_size, device, tag=f"[{variant} offline]",
        )
        save_model(out / f"{variant}_offline.pt", model, normalizer)
        rec = {"offline_fit": hist, "oc": []}

        for it in range(args_cli.oc_iters):
            runner = TertRunner(model, normalizer, env.num_envs, device)
            chunk, stats = rollout(env, runner, teacher, args_cli.oc_steps)
            log(f"[{variant}] OC iter {it}: student rollout {stats}")
            chunks.append(chunk)
            h = fit(
                model, WindowSampler(chunks, K, normalizer, device), args_cli.oc_updates,
                args_cli.lr * 0.5, args_cli.batch_size, device, warmup=200, tag=f"[{variant} OC {it}]",
            )
            rec["oc"].append({"iter": it, "student_rollout_before_fit": stats, "fit": h})
        # final on-policy check after the last fit
        runner = TertRunner(model, normalizer, env.num_envs, device)
        _, stats = rollout(env, runner, teacher, args_cli.oc_steps, record=False)
        rec["final_student_rollout"] = stats
        log(f"[{variant}] after OC: {stats}")
        save_model(out / f"{variant}_oc.pt", model, normalizer)
        report["variants"][variant] = rec
        del chunks[1:]
        torch.cuda.empty_cache()
        (out / "distill_report.json").write_text(json.dumps(report, indent=2))
    log("distillation done")


TERRAIN_NAMES = {
    "pyramid_stairs": "stairs_down",  # spawn on the top platform, walk off it
    "pyramid_stairs_inv": "stairs_up",
    "boxes": "boxes",
    "random_rough": "rough",
    "hf_pyramid_slope": "slope_down",
    "hf_pyramid_slope_inv": "slope_up",
}


def configure_eval_cfg(env_cfg):
    gen = env_cfg.scene.terrain.terrain_generator
    for sub in gen.sub_terrains.values():
        sub.proportion = 1.0  # one column per terrain type
    gen.num_cols = len(gen.sub_terrains)
    gen.num_rows = args_cli.eval_levels
    gen.curriculum = True
    env_cfg.curriculum.terrain_levels = None  # levels stay where we put them
    env_cfg.events.push_robot = None
    env_cfg.events.base_external_force_torque = None
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (args_cli.eval_speed, args_cli.eval_speed)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.heading = (0.0, 0.0)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1.0e6, 1.0e6)
    cmd.debug_vis = False
    return list(gen.sub_terrains.keys())


@torch.no_grad()
def evaluate(env, runner, level_ids, type_ids, types):
    """One 20 s episode per robot; everything after its first termination is masked out."""
    u = env.unwrapped
    robot = u.scene["robot"]
    N, device = env.num_envs, u.device
    obs = env.reset()[0]["policy"]
    runner.reset()
    start = robot.data.root_pos_w.torch.clone()
    settled = start.clone()  # base position once the drop from spawn height is over
    alive = torch.ones(N, dtype=torch.bool, device=device)
    fell = torch.zeros(N, dtype=torch.bool, device=device)
    end_pos = start.clone()
    steps = torch.zeros(N, device=device)
    track_err = torch.zeros(N, device=device)
    smooth = torch.zeros(N, device=device)
    power = torch.zeros(N, device=device)
    last_action = torch.zeros(N, ACT, device=device)
    cmd_xy = torch.tensor([args_cli.eval_speed, 0.0], device=device)
    for t in range(args_cli.eval_steps):
        action = runner.act(obs)
        obs_td, _, dones, extras = env.step(action)
        obs = obs_td["policy"]
        dones = dones.bool()
        tout = extras.get("time_outs", torch.zeros_like(dones)).bool()
        a = alive.float()
        vel_b = robot.data.root_lin_vel_b.torch[:, :2]
        track_err += a * (vel_b - cmd_xy).norm(dim=-1)
        if t > 0:
            smooth += a * (action - last_action).abs().sum(-1)
        power += a * (robot.data.applied_torque.torch * robot.data.joint_vel.torch).abs().sum(-1)
        steps += a
        pos = robot.data.root_pos_w.torch
        if t == 25:
            settled = pos.clone()
        end_pos = torch.where((alive & ~dones)[:, None], pos, end_pos)
        fell |= alive & dones & ~tout
        alive &= ~dones
        last_action = action
        runner.reset(dones.nonzero(as_tuple=False).flatten())
    disp = end_pos - start
    per_env = {
        "survived": (~fell).float(),
        "distance_m": disp[:, 0],
        "dz_m": end_pos[:, 2] - settled[:, 2],  # climb (+) or descent (-) after settling
        "track_err_mps": track_err / steps.clamp_min(1),
        "action_change": smooth / (steps - 1).clamp_min(1),
        "power_w": power / steps.clamp_min(1),
    }
    table = {}
    for ti, tname in enumerate(types):
        for lv in range(args_cli.eval_levels):
            sel = (type_ids == ti) & (level_ids == lv)
            table[f"{TERRAIN_NAMES.get(tname, tname)}/L{lv}"] = {k: float(v[sel].mean()) for k, v in per_env.items()}
    overall = {k: float(v.mean()) for k, v in per_env.items()}
    return {"overall": overall, "cells": table}


def stage_eval(env, out, device, types):
    u = env.unwrapped
    terrain = u.scene.terrain
    N = env.num_envs
    n_types, n_levels = len(types), args_cli.eval_levels
    idx = torch.arange(N, device=device)
    type_ids = (idx // (N // n_types)) % n_types
    level_ids = idx % n_levels
    terrain.terrain_types[:] = type_ids
    terrain.terrain_levels[:] = level_ids
    terrain.env_origins[:] = terrain.terrain_origins[level_ids, type_ids]

    policies = {}
    tmlp, tdim = load_mlp_actor(args_cli.teacher, device)
    policies["teacher (privileged)"] = lambda: MLPRunner(tmlp, tdim)
    if args_cli.blind_ppo:
        bmlp, bdim = load_mlp_actor(args_cli.blind_ppo, device)
        policies["PPO (blind MLP)"] = lambda: MLPRunner(bmlp, bdim)
    for variant in args_cli.variants.split(","):
        for kind in ("offline", "oc"):
            path = out / f"{variant}_{kind}.pt"
            if path.exists():
                model, norm = load_model(path, device)
                label = {"tert": "TERT", "nohist": "TERT no-history"}[variant]
                label += "" if kind == "oc" else " w/o OC"
                policies[label] = (lambda m=model, nz=norm: TertRunner(m, nz, N, device))

    results = {"grid": {"types": [TERRAIN_NAMES.get(t, t) for t in types], "levels": n_levels,
                        "robots": N, "speed_cmd": args_cli.eval_speed, "seconds": args_cli.eval_steps * u.step_dt},
               "policies": {}}
    for name, make in policies.items():
        torch.manual_seed(args_cli.seed)
        log(f"evaluating {name}")
        res = evaluate(env, make(), level_ids, type_ids, types)
        log(f"{name}: {res['overall']}")
        results["policies"][name] = res
        (out / "eval_results.json").write_text(json.dumps(results, indent=2))
    log("evaluation done")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    out = Path(args_cli.out)
    out.mkdir(parents=True, exist_ok=True)
    env_cfg.seed = args_cli.seed
    types = None
    if args_cli.stage == "eval":
        types = configure_eval_cfg(env_cfg)
        n_cells = len(types) * args_cli.eval_levels
        env_cfg.scene.num_envs = n_cells * args_cli.eval_per_cell
    else:
        env_cfg.scene.num_envs = args_cli.num_envs
    with launch_simulation(env_cfg, args_cli):
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        device = env.unwrapped.device
        torch.manual_seed(args_cli.seed)
        (out / f"{args_cli.stage}_args.json").write_text(json.dumps(vars(args_cli), indent=2, default=str))
        if args_cli.stage == "distill":
            stage_distill(env, out, device)
        else:
            stage_eval(env, out, device, types)
        env.close()


if __name__ == "__main__":
    main()
