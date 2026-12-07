#!/usr/bin/env python
"""Collate every latent-search round into one markdown table + find the best cells.

Reads the per-cell eval.csv of the single-z and sequence phases (round 3 = search started from the reference,
round 4 = search started from the reward-inference latent) and prints:
  1. one row per checkpoint x task with the six headline latents, side by side;
  2. the top cells by dense eval reward, with their align cost and success rate;
  3. the round-3 vs round-4 difference on the identical weights (the z_0 ablation).

    .venv/bin/python temp/latent_report.py --out logs/latent_search/REPORT_data.md
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

TASKS = ["reach", "lift_center", "lift_left", "lift_right", "lift_far_left", "lift_far_right"]
CKPTS = ["fb_best", "fb_latest", "fbcpr_best", "fbcpr_latest"]
PHASES = {  # round -> (single-z phase dir, sequence phase dir, z_0 label)
    "r3": ("v3_single", "v3_seq", "reference"),
    "r4": ("v4_single", "v4_seq", "reward_inference"),
}
# method name in eval.csv -> short column label
COLS = [("reward", "REWARD"), ("search", "SEARCH"), ("search_mean_z", "srch_mu"),
        ("goal", "goal"), ("track", "track")]
SEQ_COLS = [("seq_best", "SEQ"), ("seq_mu", "seq_mu"), ("single_reward", "REWARD*"),
            ("single_search", "SEARCH*"), ("random_seq", "rnd_seq")]


def cell(root: str, ckpt: str, task: str) -> dict[str, dict[str, str]]:
    """one cell's eval.csv, keyed by method name (the first column is named "z" but holds the method)."""
    path = Path("logs/latent_search") / root / f"ckpt_v3__{ckpt}" / task / "eval.csv"
    if not path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            name = row.get("method") or row.get("z") or "?"
            out[str(name)] = row
    return out


def val(rows: dict[str, dict[str, str]], method: str, key: str = "reward_mean") -> str:
    row = rows.get(method)
    if row is None or row.get(key, "") == "":
        return "-"
    return f"{float(row[key]):.0f}"


def num(rows: dict[str, dict[str, str]], method: str, key: str) -> float | None:
    row = rows.get(method)
    if row is None or row.get(key, "") == "":
        return None
    return float(row[key])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="logs/latent_search/REPORT_data.md")
    p.add_argument("--top", type=int, default=12)
    args = p.parse_args()

    lines: list[str] = []
    best: list[tuple[float, str, str, str, float, float]] = []

    for round_name, (single_dir, seq_dir, z0) in PHASES.items():
        lines.append(f"\n### round {round_name} — search initialised from **{z0}** "
                     f"(`{single_dir}`, `{seq_dir}`)\n")
        header = ("| checkpoint | task | " + " | ".join(lab for _, lab in COLS)
                  + " | " + " | ".join(lab for _, lab in SEQ_COLS) + " |")
        lines.append(header)
        lines.append("|" + "---|" * (2 + len(COLS) + len(SEQ_COLS)))
        for ck in CKPTS:
            for task in TASKS:
                s, q = cell(single_dir, ck, task), cell(seq_dir, ck, task)
                row = [f"`{ck}`", task.replace("lift_", "")]
                row += [val(s, m) for m, _ in COLS]
                row += [val(q, m) for m, _ in SEQ_COLS]
                lines.append("| " + " | ".join(row) + " |")
                for src, methods in ((s, COLS), (q, SEQ_COLS)):
                    for m, lab in methods:
                        rew = num(src, m, "reward_mean")
                        if rew is None or m.startswith("single_") or m == "random":
                            continue
                        best.append((rew, f"{ck}/{task}", f"{round_name}:{lab}", "",
                                     num(src, m, "align_cost") or float("nan"),
                                     num(src, m, "success_rate") or 0.0))
        # six-task means for this round
        lines.append("")
        for ck in CKPTS:
            means = []
            for src_dir, methods in ((single_dir, COLS), (seq_dir, SEQ_COLS)):
                for m, lab in methods:
                    vals = [num(cell(src_dir, ck, t), m, "reward_mean") for t in TASKS]
                    vals = [v for v in vals if v is not None]
                    if vals and not m.startswith("single_"):
                        means.append(f"{lab} {sum(vals) / len(vals):.1f}")
            lines.append(f"**`{ck}`** six-task mean: " + ", ".join(means))

    lines.append(f"\n### top {args.top} cells by dense eval reward (any round, any method)\n")
    lines.append("| reward | checkpoint/task | round:method | align | success |")
    lines.append("|---|---|---|---|---|")
    for rew, where, how, _, align, succ in sorted(best, reverse=True)[:args.top]:
        lines.append(f"| **{rew:.1f}** | {where} | {how} | {align:.3f} | {succ:.2f} |")

    lines.append("\n### the z_0 ablation (identical `ckpt_v3` weights, identical eval episodes)\n")
    lines.append("| checkpoint | task | REWARD r3 -> r4 | SEARCH r3 -> r4 | SEQ r3 -> r4 |")
    lines.append("|---|---|---|---|---|")
    agg: dict[str, list[float]] = {}
    for ck in CKPTS:
        for task in TASKS:
            r3s, r4s = cell("v3_single", ck, task), cell("v4_single", ck, task)
            r3q, r4q = cell("v3_seq", ck, task), cell("v4_seq", ck, task)
            out = []
            for rows3, rows4, m in ((r3s, r4s, "reward"), (r3s, r4s, "search"), (r3q, r4q, "seq_best")):
                a, b = num(rows3, m, "reward_mean"), num(rows4, m, "reward_mean")
                out.append(f"{a:.0f} -> {b:.0f}" if a is not None and b is not None else "-")
                if a is not None and b is not None:
                    agg.setdefault(m, []).append(b - a)
            lines.append(f"| `{ck}` | {task.replace('lift_', '')} | " + " | ".join(out) + " |")
    lines.append("")
    for m, lab in (("reward", "REWARD (the baseline itself)"), ("search", "SEARCH"), ("seq_best", "SEQ")):
        d = agg.get(m, [])
        if d:
            lines.append(f"**mean {lab}**, r4 - r3 over {len(d)} cells: "
                         f"{sum(d) / len(d):+.1f}  (mean |delta| {sum(abs(x) for x in d) / len(d):.1f})")

    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text)
    print(text)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
