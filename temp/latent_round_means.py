#!/usr/bin/env python3
"""Six-task mean of every z-selection method, per sweep phase — the round-over-round comparison table.

Reads logs/latent_search/<phase>/<run dir>/eval.csv (written by both so101_latent_search.py and
so101_seq_search.py; the first column is called `z` but holds the method name) and averages reward_mean and
align_cost over the tasks each run covered, so rounds are comparable at a glance. A phase that covered fewer
than six tasks is reported with its task count.

Usage:
    cd /home/charles/Robotic-Arm-FB-CPR
    .venv/bin/python temp/latent_round_means.py --roots search_es v2_single v3_single v2_seq v3_seq
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

# canonical column order with short headers (fifteen methods x 11 chars still fits a terminal). The sequence
# phase re-scores the single-z latents on its own eval episodes and names those rows `single_*`, so they are
# columns too — they are what makes seq vs single-z a same-episode comparison.
METHODS = [("goal", "goal"), ("trajmean", "trajmean"), ("track", "track"), ("reward", "REWARD"),
           ("search", "SEARCH"), ("search_mean_z", "srch_mu"), ("seq_start", "seq_start"),
           ("seq_best", "SEQ"), ("seq_mu", "seq_mu"), ("random", "rnd_z"), ("random_seq", "rnd_seq"),
           ("single_goal", "s_goal"), ("single_reward", "s_REWARD"), ("single_search", "s_SEARCH"),
           ("single_search_mean_z", "s_srch_mu")]
W = 11


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", required=True, help="phase dir names under logs/latent_search")
    p.add_argument("--root-dir", default="logs/latent_search")
    p.add_argument("--align", action="store_true", help="print mean align cost instead of mean dense reward")
    args = p.parse_args()

    field = "align_cost" if args.align else "reward_mean"
    # data[(phase, ckpt)][method] = list of per-task values
    data: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    tasks_seen: dict[tuple[str, str], set[str]] = defaultdict(set)

    for phase in args.roots:
        base = os.path.join(args.root_dir, phase)
        try:
            runs = sorted(os.listdir(base))
        except OSError as exc:
            print(f"!! cannot list {base}: {exc}")
            continue
        for run in runs:
            run_dir = os.path.join(base, run)
            ckpt = re.sub(r"^ckpt[^_]*__", "", run)
            try:
                task_names = sorted(os.listdir(run_dir)) if os.path.isdir(run_dir) else []
            except OSError as exc:
                print(f"!! cannot list {run_dir}: {exc}")
                continue
            for task in task_names:
                path = os.path.join(run_dir, task, "eval.csv")
                if not os.path.isfile(path):
                    continue
                try:
                    with open(path, newline="") as fh:
                        rows = list(csv.DictReader(fh))
                except (OSError, csv.Error) as exc:
                    print(f"!! cannot read {path}: {exc}")
                    continue
                for row in rows:
                    method = str(row.get("method") or row.get("z") or "?")
                    raw = row.get(field, "")
                    if not raw:
                        continue
                    try:
                        data[(phase, ckpt)][method].append(float(raw))
                        tasks_seen[(phase, ckpt)].add(task)
                    except ValueError:
                        continue

    cols = [(m, lab) for m, lab in METHODS if any(m in v for v in data.values())]
    print(f"\nsix-task mean {field}  (mean over the tasks each phase covered; uppercase = the headline methods)")
    print(f"{'phase / checkpoint':<32}" + "".join(f"{lab:>{W}}" for _, lab in cols))
    for (phase, ckpt) in sorted(data):
        cells = []
        for m, _lab in cols:
            vals = data[(phase, ckpt)].get(m, [])
            cells.append(f"{sum(vals) / len(vals):>{W}.1f}" if vals else f"{'-':>{W}}")
        n = len(tasks_seen[(phase, ckpt)])
        print(f"{phase + '/' + ckpt:<32}" + "".join(cells) + f"   ({n} tasks)")

    print("\nnote: a phase covers 6 tasks x 4 checkpoints = 24 cells; '-' means that phase never scored that")
    print("method. The eval protocol (env, 10 episodes, seed 1000) is identical across phases, so means are")
    print("comparable between rounds; within one phase the rows are also on identical episodes.")


if __name__ == "__main__":
    main()
