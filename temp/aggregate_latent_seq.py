#!/usr/bin/env python
"""aggregate_latent_seq.py — table and figure for the latent SEQUENCE search runs.

Reads the per-(checkpoint, task) outputs of src/latent_search/so101_seq_search.py (eval.csv + summary.json) and
prints, for every checkpoint, one row per task with the align cost and the dense eval reward of each way of
choosing the latent:

    single_goal / single_reward / single_search / single_search_mean_z
        a single z held for the whole episode, tiled over the sequence (from the single-z run --single-phase)
    track    Motivo's zero-shot tracking latent, z_t = mean B(g_{t+1..t+8})
    seq_best / seq_mu  the LSO sequence: best sampled sequence / the final mean sequence
    random_seq random unit-norm sequence (the floor)

All eval rows come from the same seeded episodes (eval_seed 1000, eval_episodes 10), so differences are paired.
Usage:  .venv/bin/python temp/aggregate_latent_seq.py --roots logs/latent_search/search_seq \
            [--roots logs/latent_search/search_seq_wide] [--out renders/latent_seq]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

TASKS = ["lift_center", "lift_left", "lift_right", "lift_far_left", "lift_far_right", "reach"]
METHODS = ["single_goal", "track", "single_reward", "single_search", "single_search_mean_z",
           "seq_best", "seq_mu", "random_seq"]


def read_eval(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    try:
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                name = str(r.get("z") or r.get("method") or "?")
                out[name] = {k: float(v) for k, v in r.items() if k != "z" and v not in (None, "")}
    except FileNotFoundError:
        pass                                    # a task the run did not cover (or has not reached yet)
    except OSError as exc:
        print(f"  ! {path}: {exc}")
    return out


def read_summary(path: Path) -> dict:
    try:
        with path.open() as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  ! {path}: {exc}")
        return {}


def collect(root: Path) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """root/ckpt_label/task/… -> {ckpt_label: {task: {method: metrics}}}"""
    res: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    if not root.is_dir():
        print(f"  ! no such root: {root}")
        return res
    for label in sorted(p.name for p in root.iterdir() if p.is_dir()):
        for task in TASKS:
            ev = read_eval(root / label / task / "eval.csv")
            if ev:
                res.setdefault(label, {})[task] = ev
    return res


def cell(m: dict[str, float] | None) -> str:
    if m is None:
        return "        -        "
    return f"{m.get('align_cost', float('nan')):.3f}→{m.get('reward_mean', float('nan')):6.1f}"


def report(root: Path, data: dict) -> list[dict]:
    rows: list[dict] = []
    for label, tasks in data.items():
        print(f"\n{'=' * 118}\n{label}   (align cost 1-cos vs the expert, then dense eval reward; "
              f"10 episodes seed 1000)\n{'=' * 118}")
        head = f"{'task':15s}" + "".join(f"{m:>20s}" for m in METHODS)
        print(head)
        for task in TASKS:
            ev = tasks.get(task)
            if not ev:
                continue
            print(f"{task:15s}" + "".join(f"{cell(ev.get(m)):>20s}" for m in METHODS))
            rows.append({"root": root.name, "ckpt": label, "task": task,
                         **{f"{m}_align": ev.get(m, {}).get("align_cost") for m in METHODS},
                         **{f"{m}_rew": ev.get(m, {}).get("reward_mean") for m in METHODS},
                         "seq_steps": read_summary(root / label / task / "summary.json").get("seq_steps")})
        d_sr = [ev["seq_best"]["reward_mean"] - ev["single_reward"]["reward_mean"]
                for ev in tasks.values() if "seq_best" in ev and "single_reward" in ev]
        d_s1 = [ev["seq_best"]["reward_mean"] - ev["single_search"]["reward_mean"]
                for ev in tasks.values() if "seq_best" in ev and "single_search" in ev]
        c_sr = [ev["seq_best"]["align_cost"] - ev["single_reward"]["align_cost"]
                for ev in tasks.values() if "seq_best" in ev and "single_reward" in ev]
        wins = sum(1 for x in d_sr if x > 0)
        print(f"  seq_best vs single_reward: mean {np.mean(d_sr):+7.1f}  wins {wins}/{len(d_sr)}   "
              f"align {np.mean(c_sr):+.3f}" if d_sr else "  (no paired seq/single rows yet)", end="")
        print(f"   |  seq_best vs single_search: mean {np.mean(d_s1):+7.1f}" if d_s1 else "")
    return rows


def figure(root: Path, data: dict, out: Path, z0: str = "goal") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [lab for lab, tasks in data.items() if tasks]
    if not labels:
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    keys = ["single_reward", "single_search", "seq_best", "seq_mu"]
    for ax, label in zip(axes.flat, labels, strict=False):
        xs = np.arange(len(TASKS))
        w = 0.2
        for k, key in enumerate(keys):
            ys = [data[label].get(t, {}).get(key, {}).get("reward_mean", np.nan) for t in TASKS]
            ax.bar(xs + (k - 1.5) * w, ys, width=w, label=key.replace("single_", "single-z ").replace("seq_", "seq "))
        ax.set_xticks(xs, [t.replace("lift_", "") for t in TASKS], fontsize=8)
        d = [data[label][t]["seq_best"]["reward_mean"] - data[label][t]["single_reward"]["reward_mean"]
             for t in data[label] if "seq_best" in data[label][t] and "single_reward" in data[label][t]]
        ax.set_title(f"{re.sub(r'^ckpt[^_]*__', '', label)}  seq−reward {np.mean(d):+.1f}" if d else label,
                     fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes.flat[len(labels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8, ncol=2)
    fig.suptitle(f"latent SEQUENCE search (LSO, {root.name}) vs the single-z search and the reward-search baseline — "
                 f"both searches initialised from z_0 = {z0}")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    try:
        fig.savefig(out, dpi=150)
        print(f"\nwrote {out}")
    except OSError as exc:
        print(f"  ! could not write {out}: {exc}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", action="append", default=[], help="logs/latent_search/search_seq[/...]")
    p.add_argument("--out", default="renders/latent_seq_comparison.png")
    p.add_argument("--csv", default="", help="default: one table_<phase>.csv per root (an explicit path would "
                                               "collide between phases and silently drop the earlier one)")
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--z0", default="goal", help="what the searches were initialised from (mu | rewardz): labels only")
    args = p.parse_args()
    rows: list[dict] = []
    per_root: dict[Path, list[dict]] = {}
    for r in args.roots:
        root = Path(r)
        print(f"\n######## {root}")
        data = collect(root)
        per_root[root] = report(root, data)
        rows += per_root[root]
        if not args.no_figure:
            # one figure per phase; a --out without a suffix would otherwise collide across --roots
            stem = args.out if Path(args.out).suffix else f"{args.out}.png"
            figure(root, data, Path(stem.replace(".png", f"_{root.name}.png")), args.z0)
    if rows:
        targets = {Path(args.csv): rows} if args.csv else {
            Path("logs/latent_search") / f"table_{root.name}.csv": rs for root, rs in per_root.items()}
        for path, rs in targets.items():
            cols = list(rs[0])
            try:
                with open(path, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=cols)
                    w.writeheader()
                    w.writerows(rs)
                print(f"wrote {path} ({len(rs)} rows)")
            except OSError as exc:
                print(f"  ! could not write {path}: {exc}")


if __name__ == "__main__":
    main()
