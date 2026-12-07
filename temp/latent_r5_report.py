#!/usr/bin/env python3
"""Round-5 collator: one table per cost function, both z forms, mean over the search seeds.

Round 5 differs from rounds 1-4 in the protocol, so its numbers must not be averaged with theirs:
4 references in the align cost, 4 randomized starts in the task-aware costs, 30 eval episodes, and the
search repeated with 3 independent seeds per cell. This script reports each seed and the seed-to-seed
spread, because the spread is what makes a 10-episode difference meaningless and a 300-point one real.

  cd /home/charles/Robotic-Arm-FB-CPR
  .venv/bin/python temp/latent_r5_report.py
"""
from __future__ import annotations

import argparse
import csv
import statistics as stats
from pathlib import Path

PHASES = ("single_align", "seq_align", "single_reward", "seq_reward", "single_hold", "seq_hold")
FORM = {"single": "one z per task", "seq": "one z per timestep"}
# eval.csv rows are keyed by the latent name the search script wrote.
METHODS = {
    "goal": "GOAL", "trajmean": "TRAJ_MEAN", "reward": "z_reward", "random": "RANDOM",
    "search": "SEARCHED", "search_mean_z": "POP_MEAN",
    "seq_best": "SEARCHED", "seq_mu": "POP_MEAN", "track": "TRACK", "random_seq": "RANDOM_SEQ",
    "hybrid": "HYBRID", "hybrid_tail_only": "TAIL_ONLY",
    "single_goal": "GOAL", "single_reward": "z_reward", "single_search": "SEARCHED",
    "single_search_mean_z": "POP_MEAN",
}
WANT = ("z_reward", "SEARCHED", "POP_MEAN", "TRACK", "HYBRID", "TAIL_ONLY", "GOAL", "RANDOM", "RANDOM_SEQ")


def read_cells(root: Path, run: str) -> dict[tuple[str, str], dict[str, list[dict[str, str]]]]:
    out: dict[tuple[str, str], dict[str, list[dict[str, str]]]] = {}
    for ev in sorted(root.glob("*/*/eval.csv")):
        task = ev.parent.name
        ck = ev.parent.parent.name
        cell = out.setdefault((ck, task), {})
        try:
            with ev.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
        except OSError as exc:
            print(f"!! cannot read {ev}: {exc}")
            continue
        for r in rows:
            name = r.get("method") or r.get("z") or "?"
            cell.setdefault(METHODS.get(name, name), []).append({"run": run, **r})
    return out


def num(row: dict[str, str], col: str) -> float:
    try:
        return float(row[col])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def fmt(v: float, nd: int = 1) -> str:
    return "-" if v != v else f"{v:.{nd}f}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="logs/latent_search")
    p.add_argument("--runs", default="1,2,3")
    p.add_argument("--out", default="logs/latent_search/r5_report.txt")
    args = p.parse_args()
    root = Path(args.root)
    runs = args.runs.split(",")
    lines: list[str] = []
    per_phase: dict[str, dict] = {}

    for ph in PHASES:
        form, cost = ph.split("_", 1)
        cells: dict[tuple[str, str], dict[str, list[dict[str, str]]]] = {}
        nruns = 0
        for run in runs:
            d = root / f"r5_{ph}_run{run}"
            if not d.exists():
                continue
            nruns += 1
            for cell, meth in read_cells(d, run).items():
                dest = cells.setdefault(cell, {})
                for m, rows in meth.items():
                    dest.setdefault(m, []).extend(rows)
        if not cells:
            continue
        per_phase[ph] = cells
        lines.append("=" * 112)
        lines.append(f"{FORM[form]}  |  cost = {cost}  |  {nruns} search seed(s)  |  {len(cells)} cells")
        lines.append("=" * 112)
        head = f"{'ckpt/task':26s}{'method':12s}{'align':>8s}{'task cost':>10s}{'hold strict':>12s}{'reward':>16s}{'success':>9s}"
        lines.append(head)
        deltas: list[float] = []
        for (ck, task) in sorted(cells):
            short = ck.replace("ckpt_v3__", "")
            lines.append(f"--- {short} / {task}")
            for m in WANT:
                rows = cells[(ck, task)].get(m)
                if not rows:
                    continue
                rw = [num(r, "reward_mean") for r in rows]
                sc = [num(r, "success_rate") for r in rows]
                al = [num(r, "align_cost") for r in rows]
                tc = [num(r, "task_cost") for r in rows]
                hs = [num(r, "hold_strict") for r in rows]
                spread = f" +-{(max(rw) - min(rw)) / 2:.0f}" if len(rw) > 1 and max(rw) == max(rw) else ""
                mean = sum(rw) / len(rw)
                lines.append(f"{'':26s}{m:12s}{fmt(stats.mean(al), 3):>8s}{fmt(stats.mean(tc), 3):>10s}"
                             f"{fmt(stats.mean(hs), 4):>12s}{mean:>10.1f}{spread:>6s}{stats.mean(sc):>9.2f}")
                if m == "SEARCHED" and rows and (zr := cells[(ck, task)].get("z_reward")):
                    deltas.append(mean - sum(num(r, "reward_mean") for r in zr) / len(zr))
        if deltas:
            wins = sum(1 for d in deltas if d > 0)
            lines.append(f"  {'':26s}mean delta (searched z - production z): {sum(deltas) / len(deltas):+8.1f}"
                         f"   wins {wins}/{len(deltas)}")
        lines.append("")

    # cost-function comparison at matched budget: same z form, same checkpoint/task, which cost generalizes?
    lines.append("=" * 112)
    lines.append("COST VS COST (same z form, same checkpoint/task; eval reward of the searched z)")
    lines.append("=" * 112)
    for form in ("single", "seq"):
        have = [ph for ph in PHASES if ph in per_phase and ph.startswith(form)]
        common = None
        for ph in have:
            common = set(per_phase[ph]) if common is None else common & set(per_phase[ph])
        if not common:
            continue
        rows_out = []
        for cell in sorted(common):
            vals = {}
            for ph in have:
                rws = per_phase[ph][cell].get("SEARCHED", [])
                vals[ph.split("_", 1)[1]] = sum(num(r, "reward_mean") for r in rws) / len(rws) if rws else float("nan")
            rows_out.append((cell, vals))
        cols = [ph.split("_", 1)[1] for ph in have]
        lines.append(f"  {form:7s} " + " ".join(f"{c:>10s}" for c in cols) + "   (align / reward / hold)")
        means = [stats.mean([v[c] for _, v in rows_out if v[c] == v[c]]) for c in cols]
        for cell, vals in rows_out:
            lines.append(f"    {cell[0].replace('ckpt_v3__', '') + '/' + cell[1]:30s} "
                         + " ".join(f"{vals[c]:>10.1f}" for c in cols))
        lines.append(f"    {'MEAN':30s} " + " ".join(f"{m:>10.1f}" for m in means))
    txt = "\n".join(lines) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
