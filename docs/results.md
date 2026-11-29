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

Next runs, in order: train longer; drop base linear velocity from the student's input (the
deployment-realistic setting, where history should matter most); add contact forces and
dynamics parameters to the teacher; three training seeds.

## Online-correction curve

![online correction](../results/isaaclab_a1/online_correction.png)

Measured during training rollouts, where the terrain curriculum keeps pushing successful
robots onto harder terrain. That is why the fall rate creeps back up after round 2, and why
the fixed evaluation grid above, not this curve, is the comparison to quote.
