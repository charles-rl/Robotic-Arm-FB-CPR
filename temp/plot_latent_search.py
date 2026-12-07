#!/usr/bin/env python
"""plot_latent_search.py — figures for the latent-search vs reward-search comparison.

Three figures, all read from the sweep output (eval.csv / summary.json / curve.csv):
  latent_vs_reward_<algo>.png  one panel per checkpoint, dense eval reward of every z-producing method.
  latent_curves_<algo>.png     does the search actually descend: best cost and population-mean cost per generation.
  align_start_vs_best.png      align cost of the start z vs the best z, per task and checkpoint.

The first version of these plots lived inside temp/aggregate_latent_search.py, but one shared axis for four
checkpoints x four methods was unreadable, so the checkpoint became the panel dimension here.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

METHODS = ["goal", "trajmean", "reward", "search", "search_mean_z"]
LABEL = {
    "goal": "goal_inference",
    "trajmean": "mean B of traj (= encode_expert)",
    "random": "random z",
    "reward": "REWARD SEARCH (current)",
    "search": "LATENT SEARCH (best z)",
    "search_mean_z": "LATENT SEARCH (pop. mean z)",
}
COLOR = {"goal": "tab:blue", "trajmean": "tab:orange", "random": "grey",
         "reward": "green", "search": "tab:red", "search_mean_z": "darkred"}
BARRED = ["goal", "trajmean", "reward", "search"]


def load(root: str) -> tuple[dict, dict, dict]:
    """(cell -> method -> eval row, cell -> summary.json, cell -> curve.csv rows) for one sweep phase."""
    ev: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    sums: dict[tuple[str, str], dict] = {}
    curves: dict[tuple[str, str], list[dict[str, str]]] = {}
    try:
        phase_dirs = [os.path.join(root, d) for d in os.listdir(root)]
    except OSError as exc:            # a missing phase directory is a normal "run the sweep first" case
        print(f"cannot list {root}: {exc}")
        return ev, sums, curves
    for path in sorted(phase_dirs):
        ckpt = os.path.basename(path).replace("ckpt_snapshot__", "")
        try:
            task_dirs = sorted(os.listdir(path))
        except OSError as exc:        # not a checkpoint directory (a stray log file)
            print(f"skipping {path}: {exc}")
            continue
        for task in task_dirs:
            cell = (ckpt, task)
            try:
                with open(os.path.join(path, task, "eval.csv"), newline="") as fh:
                    ev[cell] = {str(r.get("method") or r.get("z") or "?"): r for r in csv.DictReader(fh)}
            except OSError:
                continue
            try:
                with open(os.path.join(path, task, "summary.json")) as fh:
                    sums[cell] = json.load(fh)
            except (OSError, json.JSONDecodeError):
                pass
            try:
                with open(os.path.join(path, task, "curve.csv"), newline="") as fh:
                    curves[cell] = list(csv.DictReader(fh))
            except OSError:
                pass
    return ev, sums, curves


def axes_grid(ckpts: list[str], figsize: tuple[float, float]):
    import matplotlib.pyplot as plt

    ncols = 2
    nrows = (len(ckpts) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for q in range(len(ckpts), nrows * ncols):
        axes[q // ncols][q % ncols].axis("off")
    return fig, axes, ncols


def cost(values: list[dict[str, str]], key: str) -> list[float]:
    """Column of curve.csv as floats; blank cells (gen 0 has no population-mean rollout yet) become nan."""
    out = []
    for r in values:
        raw = (r.get(key) or "").strip()
        out.append(float(raw) if raw else float("nan"))
    return out


def bar_figure(ev: dict, out_png: str, ckpts: list[str], tasks: list[str], algo: str) -> None:
    import matplotlib
    matplotlib.use("Agg")

    fig, axes, ncols = axes_grid(ckpts, (5.0 * 2, 3.4 * ((len(ckpts) + 1) // 2)))
    width = 0.2
    ymax = 0.0
    for p, ckpt in enumerate(ckpts):
        ax = axes[p // ncols][p % ncols]
        ys_all: list[float] = []
        for i, m in enumerate(BARRED):
            xs, ys, errs = [], [], []
            for j, task in enumerate(tasks):
                row = ev.get((ckpt, task), {}).get(m)
                if row is None:
                    continue
                xs.append(j + (i - 1.5) * width)
                ys.append(float(row["reward_mean"]))
                errs.append(float(row["reward_std"]) / max(float(row.get("n_eval") or 10), 1) ** 0.5)
            if xs:
                ys_all += ys
                ax.bar(xs, ys, width, yerr=errs, label=LABEL[m], color=COLOR[m])
        deltas = [float(ev[(ckpt, t)]["search"]["reward_mean"]) - float(ev[(ckpt, t)]["reward"]["reward_mean"])
                  for t in tasks if {"search", "reward"} <= set(ev.get((ckpt, t), {}))]
        ax.set_title(f"{ckpt}" + (f"   {algo} - reward = {np.mean(deltas):+.1f}" if deltas else ""), fontsize=10)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels([t.replace("lift_", "") for t in tasks], fontsize=8, rotation=30)
        ax.grid(alpha=0.3, axis="y")
        ymax = max(ymax, max(ys_all) if ys_all else 0.0)
        if p == 0:
            ax.legend(fontsize=7, loc="upper right")
    for ax in axes.flat:
        ax.set_ylim(0, ymax * 1.22)
    fig.suptitle(f"dense eval reward of the z produced by each method ({algo} phase) — identical eval episodes "
                 f"per method, error bars are sem over 10 episodes\n"
                 f"green = your current reward search, red = latent search on the expert trajectory", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def curve_figure(curves: dict, out_png: str, ckpts: list[str], tasks: list[str], algo: str) -> None:
    import matplotlib
    matplotlib.use("Agg")

    fig, axes, ncols = axes_grid(ckpts, (5.0 * 2, 3.2 * ((len(ckpts) + 1) // 2)))
    for p, ckpt in enumerate(ckpts):
        ax = axes[p // ncols][p % ncols]
        for task in tasks:
            rows = curves.get((ckpt, task))
            if not rows:
                continue
            gen = [float(r["gen"]) for r in rows]
            ax.plot(gen, cost(rows, "best_cost"), "-", lw=1.2, label=task.replace("lift_", ""))
            ax.plot(gen, cost(rows, "mean_z_cost"), "--", lw=0.9, alpha=0.55)
        ax.set_title(f"{ckpt}: solid = best z so far, dashed = population mean z", fontsize=9)
        ax.set_xlabel("generation (16 candidates x 2 references each)")
        ax.set_ylabel("align cost 1 - cos(B, B_expert)")
        ax.grid(alpha=0.3)
        if p == 0:
            ax.legend(fontsize=6, ncol=2)
    fig.suptitle(f"latent search convergence on the align objective ({algo} phase) — lower is closer to the "
                 f"expert trajectory", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def align_figure(sums: dict, out_png: str, ckpts: list[str], tasks: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")

    fig, axes, ncols = axes_grid(ckpts, (5.0 * 2, 3.2 * ((len(ckpts) + 1) // 2)))
    for p, ckpt in enumerate(ckpts):
        ax = axes[p // ncols][p % ncols]
        xs, ys = [], []
        for j, task in enumerate(tasks):
            sea = (sums.get((ckpt, task)) or {}).get("search") or {}
            if not sea:
                continue
            xs.append(j)
            ys.append([sea.get("start_cost", float("nan")), sea.get("best_cost", float("nan"))])
        if ys:
            # one line per column: start z (goal_inference) and the searched best z
            ax.plot(xs, np.array(ys), "-o", ms=4, color="tab:purple")
            for (x, pair) in zip(xs, ys, strict=True):
                ax.annotate(f"{pair[1]:.2f}", (x, pair[1]), fontsize=6, xytext=(0, -10),
                            textcoords="offset points", ha="center")
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels([t.replace("lift_", "") for t in tasks], fontsize=8, rotation=30)
        ax.set_title(f"{ckpt}: start z vs searched z", fontsize=10)
        ax.set_ylabel("align cost 1 - cos(B, B_expert)")
        ax.grid(alpha=0.3)
    fig.suptitle("the latent search always gets closer to the expert in backward-map space — "
                 "the question is whether dense reward follows", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="logs/latent_search/search_es")
    p.add_argument("--outdir", default="renders")
    args = p.parse_args()

    ev, sums, curves = load(args.root)
    if not ev:
        print(f"{args.root}: nothing to plot yet")
        return
    algo = "random" if "random" in os.path.basename(args.root) else "es"
    keys = sorted(ev)
    ckpts = sorted({k[0] for k in keys})
    tasks = sorted({k[1] for k in keys}, key=lambda t: (t == "reach", t))  # lift positions first, reach last
    try:
        os.makedirs(args.outdir, exist_ok=True)
    except OSError as exc:
        print(f"cannot create {args.outdir}: {exc}")
        return
    base = os.path.join(args.outdir, f"latent_vs_reward_{algo}.png")
    bar_figure(ev, base, ckpts, tasks, algo)
    curve_figure(curves, os.path.join(args.outdir, f"latent_curves_{algo}.png"), ckpts, tasks, algo)
    align_figure(sums, os.path.join(args.outdir, "latent_align_start_vs_best.png"), ckpts, tasks)


if __name__ == "__main__":
    main()
