"""
One-off plot of the training/eval reward curves (temp/ per AGENTS.md).

Sources, both written by src/train.py:
  * TensorBoard scalars — tensorboard_log=f"runs/{run.id}" with CWD == src/, i.e.
    src/runs/<run_id>/TQC_1/events.*.  Tags: rollout/ep_rew_mean (SB3's rolling mean over the last
    100 finished episodes), rollout/ep_len_mean, train/{actor,critic}_loss, eval/mean_reward.
  * EvalCallback npz — LOG_DIR="./models" with CWD == src/, i.e. src/models/<run_id>/eval_logs/
    evaluations.npz with keys timesteps / results [n_evals, n_eval_episodes] / ep_lengths.

    cd /home/charles/Robotic-Arm-FB-CPR && .venv/bin/python temp/plot_rewards.py --task lift
"""

from __future__ import annotations

import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")  # headless: no display on this box

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scalars(event_dir: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    ea = EventAccumulator(event_dir, size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags()["scalars"]:
        raise ValueError(f"tag {tag!r} not in {event_dir} (have: {', '.join(ea.Tags()['scalars'])})")
    pts = ea.Scalars(tag)
    return np.array([p.step for p in pts]), np.array([p.value for p in pts])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="lift", choices=["lift", "reach"])
    p.add_argument("--run-id", default=None, help="src/runs/<id>; default: the newest one whose eval length matches the task")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    # Pick the run whose evaluation episode length matches the task's max_episode_steps
    # (lift 200, reach 100) — that is how the two TQC runs are told apart.
    want_len = 200.0 if args.task == "lift" else 100.0
    runs_dir = os.path.join(SRC, "src", "runs")
    try:
        run_ids = sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []
    except OSError as exc:
        print(f"⚠️ cannot list {runs_dir}: {exc}")
        run_ids = []
    run_id = args.run_id
    if run_id is None:
        for rid in run_ids:
            npz = os.path.join(SRC, "src", "models", rid, "eval_logs", "evaluations.npz")
            if os.path.exists(npz):
                lengths = np.load(npz)["ep_lengths"]
                if lengths.size and abs(float(lengths.mean()) - want_len) < 1.0:
                    run_id = rid
                    break
    if run_id is None:
        raise ValueError(f"no run under src/runs with eval episode length {want_len:.0f}; pass --run-id")
    print(f"task={args.task}  run={run_id}")

    ev_dir = os.path.join(SRC, "src", "runs", run_id, "TQC_1")
    tr_steps, tr_rew = scalars(ev_dir, "rollout/ep_rew_mean")
    _, tr_len = scalars(ev_dir, "rollout/ep_len_mean")
    ev_steps, ev_rew = scalars(ev_dir, "eval/mean_reward")

    npz = np.load(os.path.join(SRC, "src", "models", run_id, "eval_logs", "evaluations.npz"))
    ev_all = npz["results"]  # [n_evals, n_eval_episodes]
    ev_sd = ev_all.std(axis=1)
    ev_min, ev_max = ev_all.min(axis=1), ev_all.max(axis=1)

    # The two runs differ in horizon (reach 500k, lift 1M), so derive the x-limit from the data
    # instead of hard-coding 500_000.
    horizon = int(max(tr_steps[-1], ev_steps[-1]))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.suptitle(f"{args.task}: TQC / delta_end_effector / {horizon:,} steps  (run {run_id})", fontsize=11)

    ax = axes[0]
    ax.plot(tr_steps, tr_rew, lw=1.6, color="#1f77b4", label="rollout/ep_rew_mean (last 100 eps)")
    ax.fill_between(tr_steps, 0, tr_rew, alpha=0.12, color="#1f77b4")
    ax.set_title("Training reward (SB3 rolling mean)")
    ax.set_xlabel("timesteps")
    ax.set_ylabel("episode reward")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(ev_steps, ev_rew, "o-", ms=4, lw=1.6, color="#2ca02c", label="eval mean (10 eps, deterministic)")
    ax.fill_between(ev_steps, ev_rew - ev_sd, ev_rew + ev_sd, alpha=0.25, color="#2ca02c", label="±1 std across the 10 eps")
    ax.plot(ev_steps, ev_min, lw=0.9, ls=":", color="#2ca02c", alpha=0.8, label="min / max of the 10 eps")
    ax.plot(ev_steps, ev_max, lw=0.9, ls=":", color="#2ca02c", alpha=0.8)
    best = int(ev_rew.argmax())
    ax.annotate(f"best {ev_rew[best]:.0f} @ {ev_steps[best]/1000:.0f}k",
                (ev_steps[best], ev_rew[best]), textcoords="offset points", xytext=(-70, 10), fontsize=8)
    ax.set_title("Evaluation reward (evaluate=True, hardest curriculum stage)")
    ax.set_xlabel("timesteps")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(tr_steps, tr_len, lw=1.4, color="#d62728", label="train ep_len_mean")
    ax.plot(ev_steps, npz["ep_lengths"].mean(axis=1), "o-", ms=4, lw=1.4, color="#9467bd", label="eval ep_len_mean")
    ax.axhline(want_len, ls="--", lw=1, color="k", alpha=0.6, label=f"max_episode_steps = {int(want_len)}")
    ax.set_title("Episode length")
    ax.set_xlabel("timesteps")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    for ax in axes:
        ax.set_xlim(0, horizon)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = args.out or os.path.join(SRC, "renders", f"{args.task}_training_rewards.png")
    try:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=140)
    except OSError as exc:
        print(f"⚠️ could not write {out}: {exc}")
        return
    print(f"📈 {out}")

    # Text mirror so the numbers are readable without opening the image.
    print(f"\ntraining ep_rew_mean: first {tr_rew[0]:.1f} @ {tr_steps[0]} -> last {tr_rew[-1]:.1f} @ {tr_steps[-1]}"
          f"  |  min {tr_rew.min():.1f}  max {tr_rew.max():.1f}")
    print("eval mean reward every ~50k:")
    for i in range(0, len(ev_steps), max(1, len(ev_steps) // 10)):
        print(f"   {ev_steps[i]:>7}  {ev_rew[i]:8.1f}  ±{ev_sd[i]:6.1f}   range [{ev_min[i]:.0f}, {ev_max[i]:.0f}]")


if __name__ == "__main__":
    main()
