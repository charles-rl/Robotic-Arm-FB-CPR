"""aggregate_latent_search.py — table + figures for the latent-search vs reward-search comparison.

Reads what src/latent_search/so101_latent_search.py wrote (one directory per checkpoint copy, one per task, each
with eval.csv / summary.json / curve.csv) and prints, per checkpoint, a table of

    task | method | align cost | dense reward mean +- std | success rate

then the head-to-head: latent search against reward_inference, per task and averaged over tasks. The eval
protocol here is deliberately the training runs' own Workspace.eval protocol, so the wandb eval averages
(FB best 166.58, FB-CPR best 63.55) are a valid sanity anchor and are printed for that reason.

    cd ~/Robotic-Arm-FB-CPR
    .venv/bin/python temp/aggregate_latent_search.py                     # both phases if present
    .venv/bin/python temp/aggregate_latent_search.py --roots logs/latent_search/search_es
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from typing import Any

import numpy as np

METHODS = ["random", "goal", "trajmean", "reward", "search", "search_mean_z"]
METHOD_LABEL = {
    "random": "random z",
    "goal": "goal_inference",
    "trajmean": "mean B of traj (= encode_expert)",
    "reward": "REWARD SEARCH (current)",
    "search": "LATENT SEARCH",
    "search_mean_z": "search mean-z",
}


def _ls(path: str) -> list[str]:
    """listing that tolerates a half-written sweep directory (the aggregator runs while sweeps are in flight)."""
    try:
        return sorted(os.listdir(path))
    except OSError as exc:
        print(f"  cannot list {path}: {exc}")
        return []


def load_dir(root: str) -> tuple[dict[tuple[str, str], dict[str, dict[str, str]]],
                                dict[tuple[str, str], dict[str, Any]]]:
    """(ckpt, task) -> {method: eval.csv row}, and (ckpt, task) -> summary.json."""
    ev: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    sums: dict[tuple[str, str], dict[str, Any]] = {}
    if not os.path.isdir(root):
        return ev, sums
    for ckpt in _ls(root):
        cdir = os.path.join(root, ckpt)
        if not os.path.isdir(cdir):
            continue
        for task in _ls(cdir):
            tdir = os.path.join(cdir, task)
            try:  # a half-finished sweep must still be readable
                rows: dict[str, dict[str, str]] = {}
                with open(os.path.join(tdir, "eval.csv"), newline="") as fh:
                    for r in csv.DictReader(fh):
                        # the first column holds the method name (its header is "z": the z that was evaluated)
                        rows[str(r.get("method") or r.get("z") or "?")] = r
                ev[(ckpt, task)] = rows
                with open(os.path.join(tdir, "summary.json")) as fh:
                    sums[(ckpt, task)] = json.load(fh)
            except (OSError, ValueError, KeyError) as exc:
                print(f"  skipping {tdir}: {exc}")
    return ev, sums


def fnum(row: dict[str, str] | None, key: str, digits: int = 3) -> str:
    if row is None:
        return "—"
    try:
        val = float(row[key])
    except (KeyError, TypeError, ValueError):
        return "—"
    return "—" if np.isnan(val) else f"{val:.{digits}f}"


def table(ev: dict, ckpt: str, task: str, algo: str) -> None:
    rows = ev.get((ckpt, task), {})
    if not rows:
        return
    print(f"  {task:16s} {'method':32s} {'align':>8s} {'reward':>17s} {'succ':>6s}")
    for m in METHODS:
        row = rows.get(m)
        if row is None:
            continue
        label = METHOD_LABEL[m].replace("LATENT SEARCH", f"LATENT SEARCH ({algo})")
        rew, std = fnum(row, "reward_mean", 1), fnum(row, "reward_std", 1)
        print(f"  {'':16s} {label:32s} {fnum(row, 'align_cost'):>8s} {rew + ' +- ' + std:>17s} "
              f"{fnum(row, 'success_rate', 2):>6s}")


def head_to_head(ev: dict, sums: dict, ckpt: str, tasks: list[str], algo: str) -> list[float]:
    print(f"\n### {ckpt} — latent search ({algo}) vs reward search, identical eval episodes (seed 1000+)")
    print(f"{'task':16s} {'align start':>11s} {'align best':>10s} | {'rw reward':>9s} {'se reward':>9s} "
          f"{'delta':>8s} | {'rw succ':>7s} {'se succ':>7s}")
    deltas: list[float] = []
    for task in tasks:
        rows = ev.get((ckpt, task), {})
        r, s = rows.get("reward"), rows.get("search")
        if r is None or s is None:
            continue
        sm = sums.get((ckpt, task), {})
        sea = sm.get("search") or {}               # start_cost / best_cost live under the "search" block
        delta = float(s["reward_mean"]) - float(r["reward_mean"])
        deltas.append(delta)
        print(f"{task:16s} {sea.get('start_cost', float('nan')):>11.3f} "
              f"{sea.get('best_cost', float('nan')):>10.3f} | {float(r['reward_mean']):>9.1f} "
              f"{float(s['reward_mean']):>9.1f} {delta:>+8.1f} | {float(r['success_rate']):>7.2f} "
              f"{float(s['success_rate']):>7.2f}")
    if deltas:
        print(f"{'MEAN':16s} {'':>11s} {'':>10s} | {'':>9s} {'':>9s} {np.mean(deltas):>+8.1f}")
    return deltas


def figure(ev: dict, sums: dict, ckpts: list[str], tasks: list[str], out_png: str, algo: str,
           z0: str = "goal") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(13, 10.5), gridspec_kw={"height_ratios": [2, 1]})
    # the run directory names carry the local snapshot prefix; drop it so the legends fit
    short = {c: re.sub(r"^ckpt[^_]*__", "", c) for c in ckpts}   # ckpt_snapshot__fb_best / ckpt_v2__fb_best -> fb_best
    shown = ["goal", "trajmean", "reward", "search"]
    width = 0.2
    ax = axes[0]
    ys_all: list[float] = []
    for i, m in enumerate(shown):
        xs, ys, errs = [], [], []
        for j, task in enumerate(tasks):
            for k, ckpt in enumerate(ckpts):
                row = ev.get((ckpt, task), {}).get(m)
                if row is None:
                    continue
                # nest: task cluster -> method slot -> checkpoint slot (spacing must equal the bar width,
                # otherwise the four checkpoint bars draw on top of each other)
                xs.append(j + (i - 1.5) * width + (k - (len(ckpts) - 1) / 2) * (width / len(ckpts)))
                ys.append(float(row["reward_mean"]))
                n = float(row.get("n_eval") or 10)
                errs.append(float(row["reward_std"]) / max(n, 1) ** 0.5)
        if xs:
            ys_all += ys
            # the searched bar is the only one whose meaning depends on the initialisation, so tag it
            ax.bar(xs, ys, width / len(ckpts), yerr=errs,
                   label=METHOD_LABEL[m] + (f" (start {z0})" if m == "search" else ""))
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([t.replace("lift_", "") for t in tasks])
    ax.set_ylabel("dense eval reward (env, unscaled)")
    ax.set_title(f"z from each method, all four checkpoints side by side; the searched z starts from {z0}\n"
                 "error bars are sem over eval episodes; blue/orange = FB best/latest, green/red = FB-CPR best/latest")
    ax.set_ylim(0, max(ys_all) * 1.30 if ys_all else None)
    ax.legend(fontsize=8, ncol=2, loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    for ckpt in ckpts:
        xs, ys = [], []
        for task in tasks:
            sm = sums.get((ckpt, task))
            if not sm:
                continue
            sea = sm.get("search") or {}      # the two costs live under the summary's "search" block
            xs.append(tasks.index(task))
            ys.append([sea.get("start_cost", float("nan")), sea.get("best_cost", float("nan"))])
        if ys:
            # ys is (n_tasks, 2): matplotlib plots one line per column (start costs, best costs)
            ax.plot(xs, np.array(ys), "-o", label=short[ckpt], ms=4)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([t.replace("lift_", "") for t in tasks])
    ax.set_ylabel("align cost 1 - cos(B, B_expert)")
    ax.set_title(f"left point = start z ({z0}), right = best z after {algo} search — lower is closer to the expert")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="upper right", framealpha=0.95)

    try:
        os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
        fig.savefig(out_png, dpi=140, bbox_inches="tight")
        print(f"\nwrote {out_png}")
    except OSError as exc:
        print(f"could not write {out_png}: {exc}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", default=["logs/latent_search/search_es", "logs/latent_search/search_random"])
    p.add_argument("--out", default="renders/latent_search_comparison.png")
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--z0", default="goal", help="what the search was initialised from (goal | reward): only affects "
                   "labels and titles, so the goal-initialised and reward-initialised figures read differently")
    args = p.parse_args()

    all_deltas: dict[str, list[float]] = {}
    for root in args.roots:
        ev, sums = load_dir(root)
        if not ev:
            print(f"{root}: no results yet")
            continue
        algo = "random" if "random" in os.path.basename(root) else "es"
        keys = sorted(ev)
        ckpts = sorted({k[0] for k in keys})
        tasks = sorted({k[1] for k in keys})
        print(f"\n{'=' * 78}\n{root}   ({len(keys)} task/checkpoint cells, search initialised from z_0 = {args.z0})\n{'=' * 78}")
        for ckpt in ckpts:
            print(f"\n### {ckpt}")
            for task in tasks:
                table(ev, ckpt, task, algo)
            all_deltas[f"{root}:{ckpt}"] = head_to_head(ev, sums, ckpt, tasks, algo)

        if not args.no_figure:
            figure(ev, sums, ckpts, tasks, args.out.replace(".png", f"_{os.path.basename(root)}.png"), algo, args.z0)

    if len(all_deltas) > 1:
        print("\n=== ES vs random control (same rollout budget) ===")
        for name, ds in all_deltas.items():
            if ds:
                print(f"  {name:40s} mean reward delta vs reward search: {np.mean(ds):+.1f}  (n={len(ds)})")


if __name__ == "__main__":
    main()
