# First results (Isaac Lab, Unitree A1, 29 Nov 2026)

One training seed, two evaluation seeds. Setup and every deviation from the paper are in
[`isaaclab.md`](isaaclab.md); raw numbers are in
[`results/isaaclab_a1/`](../results/isaaclab_a1/) (`summary.md`, `eval_results_seed*.json`,
`distill_report.json`).

## Headline

| Policy | Sees at run time | Survival (20 s) | Distance (m) |
|---|---|---|---|
| Teacher, PPO | proprio + 17 x 11 height scan | **87.3%** | 8.62 |
| PPO trained blind | proprio only | 68.0% | 6.02 |
| TERT, offline pass only | proprio only | 61.9% | 3.43 |
| **TERT, + online correction** | proprio only | **74.8%** | 8.00 |
| No-history TERT, offline only | proprio only | 70.4% | 7.62 |
| No-history TERT, + online correction | proprio only | 74.8% | 8.19 |

960 robots per evaluation (6 terrain types x 5 difficulty levels x 32), commanded 0.6 m/s
forward, mean of two evaluation seeds (spread between seeds at most 3.2 points).

Survival by terrain type, all levels, evaluation seed 0:

| Policy | stairs down | stairs up | boxes | rough | slope down | slope up |
|---|---|---|---|---|---|---|
| Teacher | 70% | 84% | 78% | 100% | 100% | 100% |
| PPO blind | 16% | 26% | 67% | 99% | 99% | 100% |
| TERT w/o OC | 58% | 11% | 37% | 86% | 97% | 82% |
| TERT | 49% | 46% | 66% | 98% | 100% | 100% |
| No-history TERT | 47% | 44% | 68% | 97% | 99% | 99% |

![survival by terrain](../results/isaaclab_a1/survival_by_terrain.png)

## What the numbers say

1. **Distilling a privileged teacher beats learning blind.** With the same 48 inputs, the
   distilled policy survives 74.8% vs 68.0% for PPO trained from scratch, walks 2 m further
   in 20 s, and roughly triples survival on stairs (49% / 46% vs 16% / 26%). That is the
   core claim of the teacher-student approach, and it reproduces.
2. **Online correction is the step that matters.** The offline-only transformer is the
   weakest policy (61.9%). Letting it drive and having the teacher label the states it
   reaches lifts it to 74.8%, and halves its fall rate during training rollouts
   (1.19 → 0.52–0.81 falls per robot-minute). This is the compounding-error argument from
   the README, now measured.
3. **The 20-step history did not help here.** The no-history ablation (context 1, same data,
   same correction rounds) ties TERT at 74.8%. The paper's claim that attention over
   history is what lets a blind robot handle stairs is **not** supported by this run.
   One hint the other way: in the training rollouts (curve at the bottom), TERT fell less
   than the no-history model in every round (0.52–0.83 vs 0.88–1.11 falls per robot-minute).
   Those rollouts run on the moving curriculum, so they are suggestive only.
4. **The gap to the teacher is stairs.** On rough ground and slopes every distilled policy
   is at 97–100%. On stairs the teacher is still 20–40 points ahead: a blind robot finds
   the edge of a step only by hitting it.

## Why history may not have helped, and what to try next

These are hypotheses, not findings:

- **Budget.** 20k offline updates at batch 512 and 8 correction rounds, vs the paper's
  200k updates and 10 rounds. A one-step model fits sooner, so a short budget favours it.
- **Weaker privileged signal.** This teacher sees only the height scan, not contact forces,
  friction, mass or motor gains. What the history would have to infer is therefore mostly
  terrain geometry, which this teacher itself handles poorly on stairs.
- **The 48 dims already include base linear velocity**, which a real A1 cannot measure
  directly. A velocity drop when a foot catches a step is a one-step signal, so it hands the
  no-history model part of what history would otherwise provide.
- **One training seed.** The evaluation spread is about 3 points, so a 1-point difference
  between TERT and no-history means nothing either way.

Next runs, in order: ~~drop base linear velocity from the student's input~~ (done, see below:
history then helps); train longer; add contact forces and dynamics parameters to the
teacher; three training seeds.

## Second run: students without base linear velocity (29 Nov 2026, evening)

A real A1 cannot measure its base linear velocity directly, and that signal may have given
the no-history model what history otherwise provides. So every student and the blind PPO
baseline were retrained on the 45 proprioceptive dims without it (`--student_start 3`,
blind PPO with `base_lin_vel=null`). The teacher and the budget are unchanged. Raw numbers:
[`results/isaaclab_a1_nolinvel/`](../results/isaaclab_a1_nolinvel/).

| Policy | Survival (mean of 2 eval seeds) | Distance (m) |
|---|---|---|
| Teacher, PPO (sees terrain) | 87.3% | 8.62 |
| PPO trained blind, no lin vel | 78.4% | 5.95 |
| TERT, offline pass only | 59.6% | 6.61 |
| **TERT, + online correction** | **76.0%** | **8.32** |
| No-history TERT, offline only | 56.8% | 5.16 |
| No-history TERT, + online correction | 71.6% | 7.80 |

Per seed, TERT vs no-history: 77.3% vs 73.2% and 74.7% vs 70.0%. During training
rollouts after correction, TERT fell 0.74 times per robot-minute vs 1.12 for no-history.

What changes:

1. **History now helps.** Without the velocity shortcut, the 20-step context beats the
   one-step model by about 4 points on both evaluation seeds (the gap between seeds is
   about 3), and walks 0.5 m further. That is the direction the paper claims. It is still
   one training seed, so it is evidence, not proof.
2. **Survival alone misleads.** Blind PPO without velocity survives more (78%) but walks
   least (5.95 m): on stairs up it survives 85% of episodes yet reaches only 0.77 m on the
   hardest level, because it stops at the first step. Survival and distance have to be
   read together.
3. **Distillation and online correction still carry most of the gain** (TERT offline 59.6%
   → 76.0% after correction).

## Videos

[`video_stairs_up_L1.mp4`](../results/isaaclab_a1/video_stairs_up_L1.mp4) and
[`video_stairs_down_L1.mp4`](../results/isaaclab_a1/video_stairs_down_L1.mp4): teacher,
blind PPO, then TERT (first run, with base velocity), 10 s each on the same robot slot,
camera following from the side. Made with `./scripts/run_isaaclab.sh video --eval_per_cell 2
--video_cell stairs_up/L1`. One robot per clip, so these illustrate; the tables above measure.

## Online-correction curve

![online correction](../results/isaaclab_a1/online_correction.png)

Measured during training rollouts, where the terrain curriculum keeps pushing successful
robots onto harder terrain. That is why the fall rate creeps back up after round 2, and why
the fixed evaluation grid above, not this curve, is the comparison to quote.
