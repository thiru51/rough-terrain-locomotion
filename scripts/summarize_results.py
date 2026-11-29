"""Turn distill_report.json + eval_results.json into a markdown table and plots.

    python scripts/summarize_results.py results/isaaclab_a1
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = Path(sys.argv[1])
ev = json.loads((out / "eval_results.json").read_text())
types, n_levels = ev["grid"]["types"], ev["grid"]["levels"]
policies = ev["policies"]

lines = []
g = ev["grid"]
lines.append(
    f"Grid: {len(types)} terrain types x {n_levels} difficulty levels, {g['robots']} robots, "
    f"forward command {g['speed_cmd']} m/s, {g['seconds']:.0f} s per episode.\n"
)
lines.append("| Policy | Sees | Survival | Distance (m) | Vel. error (m/s) | Action change | Power (W) |")
lines.append("|---|---|---|---|---|---|---|")
for name, res in policies.items():
    o = res["overall"]
    sees = "proprio + height scan" if "teacher" in name else "proprio only"
    lines.append(
        f"| {name} | {sees} | {o['survived']:.1%} | {o['distance_m']:.2f} | {o['track_err_mps']:.3f} "
        f"| {o['action_change']:.2f} | {o['power_w']:.0f} |"
    )

lines.append("\nSurvival by terrain type (all levels):\n")
lines.append("| Policy | " + " | ".join(types) + " |")
lines.append("|---|" + "---|" * len(types))
for name, res in policies.items():
    row = []
    for t in types:
        vals = [res["cells"][f"{t}/L{lv}"]["survived"] for lv in range(n_levels)]
        row.append(f"{sum(vals) / len(vals):.0%}")
    lines.append(f"| {name} | " + " | ".join(row) + " |")

lines.append("\nDistance (m) on the hardest level (L%d):\n" % (n_levels - 1))
lines.append("| Policy | " + " | ".join(types) + " |")
lines.append("|---|" + "---|" * len(types))
for name, res in policies.items():
    row = [f"{res['cells'][f'{t}/L{n_levels - 1}']['distance_m']:.2f}" for t in types]
    lines.append(f"| {name} | " + " | ".join(row) + " |")

dist_path = out / "distill_report.json"
if dist_path.exists():
    dr = json.loads(dist_path.read_text())
    lines.append("\nOnline correction, measured while the student drives (training terrain mix):\n")
    lines.append("| Variant | Round | Falls / robot-minute | Mean step reward |")
    lines.append("|---|---|---|---|")
    t = dr["teacher_rollout"]
    lines.append(f"| teacher | - | {t['falls_per_robot_minute']:.3f} | {t['mean_step_reward']:.4f} |")
    for v, rec in dr["variants"].items():
        for r in rec["oc"]:
            s = r["student_rollout_before_fit"]
            lines.append(f"| {v} | {r['iter']} | {s['falls_per_robot_minute']:.3f} | {s['mean_step_reward']:.4f} |")
        s = rec["final_student_rollout"]
        lines.append(f"| {v} | final | {s['falls_per_robot_minute']:.3f} | {s['mean_step_reward']:.4f} |")

(out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# survival vs difficulty, one panel per terrain type
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True)
for ax, t in zip(axes.flat, types):
    for name, res in policies.items():
        ys = [res["cells"][f"{t}/L{lv}"]["survived"] for lv in range(n_levels)]
        ax.plot(range(n_levels), ys, marker="o", label=name)
    ax.set_title(t)
    ax.set_xlabel("difficulty level")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
axes[0, 0].set_ylabel("survival over 20 s")
axes[1, 0].set_ylabel("survival over 20 s")
axes[0, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(out / "survival_by_terrain.png", dpi=130)

if dist_path.exists():
    fig, ax = plt.subplots(figsize=(6, 4))
    for v, rec in dr["variants"].items():
        xs = [r["iter"] for r in rec["oc"]] + [len(rec["oc"])]
        ys = [r["student_rollout_before_fit"]["falls_per_robot_minute"] for r in rec["oc"]]
        ys.append(rec["final_student_rollout"]["falls_per_robot_minute"])
        ax.plot(xs, ys, marker="o", label=v)
    ax.axhline(dr["teacher_rollout"]["falls_per_robot_minute"], color="k", ls="--", label="teacher")
    ax.set_xlabel("online-correction round (0 = offline-only model)")
    ax.set_ylabel("falls per robot-minute")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "online_correction.png", dpi=130)

# evaluation-seed check: same checkpoints, different spawn poses and sensor noise
seeds = sorted(out.glob("eval_results_seed*.json"))
if len(seeds) > 1:
    runs = [json.loads(p.read_text())["policies"] for p in seeds]
    extra = ["\nEvaluation-seed check (same checkpoints; spawn poses and sensor noise re-drawn):\n"]
    extra.append("| Policy | " + " | ".join(p.stem.split("_")[-1] for p in seeds) + " | mean survival | mean distance (m) |")
    extra.append("|---|" + "---|" * (len(seeds) + 2))
    for name in runs[0]:
        surv = [r[name]["overall"]["survived"] for r in runs]
        dist = [r[name]["overall"]["distance_m"] for r in runs]
        extra.append(
            f"| {name} | " + " | ".join(f"{s:.1%}" for s in surv)
            + f" | {sum(surv) / len(surv):.1%} | {sum(dist) / len(dist):.2f} |"
        )
    with open(out / "summary.md", "a") as f:
        f.write("\n".join(extra) + "\n")
    print("\n".join(extra))
