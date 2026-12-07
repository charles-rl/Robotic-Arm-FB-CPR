#!/usr/bin/env python3
"""Plot an offline FB or FB-CPR run from its stdout log (no wandb needed).

Why parse the log: metamotivo's metric dicts carry no step field (keys are B, B_norm, F1, M1, actor_loss,
fb_diag, fb_loss, fb_offdiag, orth_loss*, q, q_loss, target_M, z_norm, duration, FPS; FB-CPR adds critic_*
and disc_* terms), so the x axis is reconstructed from the print cadence: src/fb_train.py:378 prints every
`log_every_updates` (1000) and :366 evaluates every `eval_every_steps`, which the drivers set to 100 000
starting at t = 0.

Run from the repo root:
  .venv/bin/python temp/plot_fb.py --label "offline FB"  --out renders/fb_offline_training.png
  .venv/bin/python temp/plot_fb.py --label "FB-CPR" --log logs/fb_cpr.log --out renders/fb_cpr_training.png \
      --compare logs/fb_offline.log
stdout is block-buffered when redirected, so metric lines lag the tqdm progress line by several minutes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

METRIC_RE = re.compile(r"^\{'")
# The exponent sign must be inside the value group: with the old `[-0-9.eE+]+` a value printed as
# `1.5766e-05` matched only `1.5e`, float() raised, and the key was silently NaN-padded — that dropped
# 298 of the FB-CPR values (disc_wgan_gp_loss in 293 of 294 dicts) and produced the broken-looking curves.
PAIR_RE = re.compile(r"'([A-Za-z_0-9#]+)':\s*(?:np\.float64\(|)?(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf|-inf)\)?")
# Eval labels differ in spelling between the two drivers (fb_train's defaults say lift_far_left,
# temp/fb_cpr_train.py's say lift_farright), so parse whatever label precedes the reward dict and
# canonicalise by dropping underscores.
EVAL_RE = re.compile(r"^\s*([A-Za-z][A-Za-z_0-9]*): \{'reward': np\.float64\(([-0-9.]+)\)")
BEST_RE = re.compile(r"🌟 New Best Model! Avg Reward: ([-0-9.]+)")
TQDM_RE = re.compile(r"([0-9]+)/([0-9]+) \[[0-9:]+<[0-9:]+,\s*([0-9.]+)it/s\]")
# A resumed run prints its absolute update axis (src/fb_train.py and temp/fb_cpr_train.py both print
# "update axis A..B"), and its tqdm bar counts only the REMAINING updates. Recover A so the x axis and the
# progress line stay absolute instead of restarting at 0.
AXIS_RE = re.compile(r"update axis (\d+)\.\.(\d+)")


def parse(log_path: Path, log_every: int, eval_every: int) -> dict:
    raw = log_path.read_text(errors="replace").replace("\r", "\n").splitlines()
    metrics: dict[str, list[float]] = defaultdict(list)
    evals: dict[str, list[float]] = defaultdict(list)
    best: list[float] = []
    prog = (0, 0, 0.0)
    axis = (0, 0)
    pending: dict[str, float] = {}
    n_metrics = 0
    for line in raw:
        if METRIC_RE.match(line):
            n_metrics += 1
            for key, val in PAIR_RE.findall(line):
                if key in ("duration", "FPS"):
                    continue
                try:
                    metrics[key].append(float(val))
                except ValueError:
                    continue
            continue
        m = EVAL_RE.match(line)
        if m:
            pending[m.group(1)] = float(m.group(2))
            if len(pending) >= 6:
                for task, val in pending.items():
                    evals[task.replace("_", "")].append(val)
                pending = {}
            continue
        m = BEST_RE.search(line)
        if m:
            best.append(float(m.group(1)))
        for m in TQDM_RE.finditer(line):
            prog = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        m = AXIS_RE.search(line)
        if m:
            axis = (int(m.group(1)), int(m.group(2)))
    note = ""
    if axis[0] > 0 and n_metrics >= 2:
        # The first dict of a resumed run used to be printed at t == resume_step, where the upstream divisor is
        # still log_every_updates instead of 1 — every value in it is ~1/1000 of the truth, and it renders as a
        # plunge at the resume point. Detect it by scale against the next dict and drop it.
        ref = next((metrics[k] for k in ("fb_offdiag", "M1", "actor_loss") if len(metrics.get(k, [])) >= 2), [])
        if ref and ref[1] != 0 and abs(ref[0]) < 0.2 * abs(ref[1]):
            for key in list(metrics):
                if metrics[key]:
                    metrics[key].pop(0)
            n_metrics -= 1
            note = ("dropped the first metric dict (printed at t == resume_step with the old /log_every_updates "
                    "divisor, so its values were ~1/1000 of the truth)")
    return {"metrics": metrics, "evals": evals, "best": best, "prog": prog, "n": n_metrics,
            "eval_every": eval_every, "offset": axis[0], "ax_total": axis[1], "note": note}


def series(parsed: dict, key: str) -> list[float]:
    """Values for `key` padded with NaN so it lines up with the x axis even if it is missing."""
    vals = parsed["metrics"].get(key, [])
    return vals + [math.nan] * (parsed["n"] - len(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/fb_offline.log")
    ap.add_argument("--out", default="renders/fb_offline_training.png")
    ap.add_argument("--compare", default="", help="second log to overlay on the eval panel (dashed)")
    ap.add_argument("--label", default="offline FB")
    ap.add_argument("--transitions", default="5 469 987")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--cap-hours", type=float, default=10.0, help="annotates where the wall-clock cap cuts the run")
    ap.add_argument("--pre-resume-best", type=float, default=None,
                    help="best avg over tasks recorded before the resume point (drawn as a reference line)")
    ap.add_argument("--pre-crash-eval", default="",
                    help='JSON {"updates": [..], "per_task": {task: [reward, ..]}} holding evals from the part '
                         "of the run whose text log was lost, merged into the eval panel so the axis is not "
                         "dominated by empty space")
    args = ap.parse_args()

    p = parse(Path(args.log), args.log_every, args.eval_every)
    off = int(p["offset"])
    # A dict is printed at t == start (the first loop iteration that satisfies t % log_every == 0), so the k-th
    # dict sits at off + k * log_every, not (k + 1) * log_every.
    steps = [off + k * args.log_every for k in range(p["n"])]
    n_eval = min(len(v) for v in p["evals"].values()) if p["evals"] else 0
    labels = sorted(p["evals"])
    eval_steps = [off + k * args.eval_every for k in range(n_eval)]
    # Merge evals whose text log no longer exists, so the eval panel is not two clusters at opposite edges.
    ex_x: list[int] = []
    if args.pre_crash_eval and Path(args.pre_crash_eval).exists():
        try:
            side = json.loads(Path(args.pre_crash_eval).read_text())
        except (OSError, ValueError) as exc:
            raise SystemExit(f"bad --pre-crash-eval file {args.pre_crash_eval}: {exc}") from exc
        ex_x = [int(u) for u in side["updates"]]
        for task in list(p["evals"]):  # pad every existing series so index 0 lines up with ex_x[0]
            p["evals"][task] = [math.nan] * len(ex_x) + p["evals"][task]
        for task, vals in side["per_task"].items():
            key = task.replace("_", "")
            p["evals"][key] = list(vals) + p["evals"].get(key, [math.nan] * n_eval)
        labels = sorted(p["evals"])
        n_eval = min(len(v) for v in p["evals"].values())
        eval_steps = ex_x + eval_steps
    avg = [sum(v for v in (p["evals"][t][i] for t in labels) if not math.isnan(v)) / max(1, len(labels))
           for i in range(n_eval)]

    # 2 x 3 at 19x12: at 19x9 the panels were 6.3x4.5 in and the operator called them "too thin" on 2026-12-06.
    fig, axes = plt.subplots(2, 3, figsize=(19, 12))
    ax = axes[0, 0]
    for task in labels:
        ax.plot(eval_steps, p["evals"][task][:n_eval], marker="o", ms=3, lw=1.2, label=task)
    ax.plot(eval_steps, avg, lw=2.6, color="black", alpha=0.75, label="avg over tasks (best-ckpt metric)")
    if args.compare and Path(args.compare).exists():
        q = parse(Path(args.compare), args.log_every, args.eval_every)
        q_off = int(q["offset"])
        if q_off != off:
            # Overlaying two runs on one absolute axis leaves a dead band in the middle and crops one run's
            # points against the panel edge — that is what made the 2026-12-06 eval panels unreadable.
            print(f"⚠️  skipping the --compare overlay: {Path(args.compare).name} starts at update {q_off:,} "
                  f"but this run starts at {off:,}; the shared axis would be mostly empty")
        else:
            q_avg = [sum(q["evals"][t][i] for t in sorted(q["evals"])) / len(q["evals"])
                     for i in range(min(len(v) for v in q["evals"].values()))]
            ax.plot([q_off + k * args.eval_every for k in range(len(q_avg))], q_avg, lw=2.2, ls="--", color="grey",
                    label=f"avg of the other run ({Path(args.compare).stem})")
    ax.set_title(f"zero-shot eval reward per task ({n_eval} eval{'s' if n_eval != 1 else ''}, {args.eval_every:,}-update cadence)")
    ax.set_xlabel("gradient updates")
    ax.set_ylabel("env dense reward (unscaled)")
    # The legend must not sit on the curves: at 'center left' it covered the 1.5M-1.7M points. Lower-centre
    # over a near-empty band, with a solid frame, and a wider x window so no point hides under the frame.
    ax.legend(fontsize=6.5, ncol=3, loc="lower center", framealpha=0.92)
    ax.grid(alpha=0.3)
    if eval_steps:
        # Span the whole resumed segment (start .. current update), not just the eval points: with a 100 k
        # eval cadence there are only a handful of points, and a window around them left no room on the axis.
        x_lo, x_hi = min(eval_steps), max(max(eval_steps), off + p["prog"][0])
        pad = 0.05 * max(x_hi - x_lo, args.eval_every)
        ax.set_xlim(x_lo - pad, x_hi + pad)

    ax = axes[0, 1]
    for key in ("fb_diag", "fb_offdiag", "fb_loss"):
        ax.plot(steps, series(p, key), lw=1.0, label=key)
    ax.set_title("FB loss terms")
    ax.set_xlabel("gradient updates")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 2]
    ax.plot(steps, series(p, "actor_loss"), lw=1.0, color="tab:red", label="actor_loss (−Q, lower = better policy)")
    ax2 = ax.twinx()
    # plain FB logs `q`; FB-CPR logs `Q_fb` / `Q1` / `Q_discriminator` instead, so pick whichever exists.
    # (Reading a missing key through series() silently pads NaN, which is what made the CPR panel look like a
    # NaN blow-up on 2026-12-06 — there were no NaNs in either log.)
    qkey = next((k for k in ("q", "Q_fb") if k in p["metrics"]), None)
    if qkey:
        ax2.plot(steps, series(p, qkey), lw=1.0, color="tab:blue", alpha=0.7, label=qkey)
    for extra in ("Q1",):
        if extra in p["metrics"]:
            ax2.plot(steps, series(p, extra), lw=1.0, color="tab:cyan", alpha=0.6, label=extra)
    if "critic_loss" in p["metrics"]:
        ax2.plot(steps, series(p, "critic_loss"), lw=1.0, color="tab:green", alpha=0.7, label="critic_loss")
    ax.set_title("actor vs Q")
    ax.set_xlabel("gradient updates")
    ax.legend(fontsize=8, loc="lower left")
    ax2.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for key in ("M1", "F1", "B", "target_M"):
        ax.plot(steps, series(p, key), lw=1.0, ls="--" if key == "target_M" else "-", label=key)
    znorm = p["metrics"].get("z_norm", [])
    ax.set_title("M1 / F1 / B norms" + (f" (z_norm = {znorm[-1]:.1f})" if znorm else ""))
    ax.set_xlabel("gradient updates")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    for key in ("orth_loss", "orth_loss_diag", "orth_loss_offdiag"):
        ax.plot(steps, series(p, key), lw=1.0, label=key)
    ax.set_title("orthogonality regularisation (diag = −z_dim = −100 when perfect)")
    ax.set_xlabel("gradient updates")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 2]
    if "disc_loss" in p["metrics"]:  # FB-CPR only
        for key in ("disc_loss", "disc_expert_loss", "disc_train_loss", "disc_wgan_gp_loss"):
            ax.plot(steps, series(p, key), lw=1.0, label=key)
        ax2 = ax.twinx()
        ax2.plot(steps, series(p, "mean_disc_reward"), lw=1.6, color="black", alpha=0.7, label="mean_disc_reward")
        ax2.plot(steps, series(p, "Q_discriminator"), lw=1.2, color="tab:purple", alpha=0.7, label="Q_discriminator")
        ax.set_title("CPR discriminator (right: intrinsic reward / Q_disc)")
        ax2.legend(fontsize=8, loc="lower right")
    else:
        fb, orth = series(p, "fb_loss"), series(p, "orth_loss")
        tot = [a + b for a, b in zip(fb, orth, strict=True)]
        ax.plot(steps, fb, lw=1.0, label="fb_loss")
        ax.plot(steps, orth, lw=1.0, alpha=0.6, label="orth_loss")
        ax.plot(steps, tot, lw=1.6, ls="--", label="fb_loss + orth_loss")
        fin = [abs(v) for v in tot if not math.isnan(v) and v != 0]
        symlog = bool(fin and max(fin) > 1e3 * min(fin))  # symlog only when the range actually needs it
        if symlog:
            ax.set_yscale("symlog")
        ax.set_title("total FB objective" + (" (symlog)" if symlog else ""))
    ax.set_xlabel("gradient updates")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Mark the resume point on every panel (the resumed segment is a continuation, not a fresh run), and the
    # pre-resume best on the eval panel so the sparse post-resume evals have a reference to be judged against.
    if off:
        for a in axes.flat:
            a.axvline(off, color="grey", ls=":", lw=1.0, alpha=0.55)
        axes.flat[0].plot([off], [float("nan")], ls=":", color="grey", label=f"resume point ({off:,})")
    if args.pre_resume_best is not None:
        axes.flat[0].axhline(args.pre_resume_best, color="black", ls="--", lw=1.0, alpha=0.5,
                             label=f"pre-resume best avg {args.pre_resume_best:g}")
        axes.flat[0].legend(fontsize=6.5, ncol=3, loc="lower center", framealpha=0.92)

    # Tick labels in plain millions: matplotlib's "1e6" offset text reads like the axis is truncated.
    for a in axes.flat:
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v:.0f}"))

    cur, total, rate = p["prog"]
    abs_cur, abs_total = off + cur, (int(p["ax_total"]) or off + total)
    # The cap clock starts when the process starts, so it cuts `offset + rate * cap` on the absolute axis.
    cut = min(abs_total, off + int(rate * args.cap_hours * 3600)) if total and rate else 0
    fig.suptitle(
        f"{args.label} on {args.transitions} transitions (reach 500k + 5 x lift 1M forced positions) — "
        f"update {abs_cur:,}/{abs_total:,} at {rate:.1f} it/s"
        + (f" (resumed at {off:,}, bar shows the remaining {cur:,}/{total:,})" if off else "")
        + f"; {args.cap_hours:.0f} h wall-clock cap cuts it near {cut:,}",
        fontsize=12,
    )
    # Move the eval panel's legend out of the axes entirely: in-panel placements kept landing on the curves
    # (center-left hid the 1.5M-1.7M points; lower-centre hid the expert-level points at the resume point).
    eval_panel = axes.flat[0]
    panel_legend = eval_panel.get_legend()
    if panel_legend is not None:
        handles = panel_legend.legend_handles
        texts = [t.get_text() for t in panel_legend.get_texts()]
        eval_panel.legend_ = None  # drop the in-panel legend outright, do not just re-style it
        # One row, centred: an anchored column layout clipped the first column off-canvas on 2026-12-06.
        fig.legend(handles, texts, loc="lower center", ncol=len(texts), fontsize=8.5, frameon=False,
                   bbox_to_anchor=(0.5, 0.004))
    fig.tight_layout(rect=(0, 0.085, 1, 0.965))  # 0.085 keeps the bottom row's tick labels clear of the legend
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    # Self-check the two things that broke repeatedly: a legend sitting on the curves, and a shared legend
    # clipped off-canvas. Verified from the drawn geometry instead of eyeballing the PNG.
    fig.canvas.draw()
    canvas_w = fig.get_size_inches()[0] * fig.dpi
    canvas_h = fig.get_size_inches()[1] * fig.dpi
    if fig.legends:
        lb = fig.legends[0].get_window_extent()
        clash = [i for i, a in enumerate(axes.flat) if lb.overlaps(a.get_window_extent())]
        # The bottom row's tick labels sit below its axes; if the legend eats that band they disappear.
        lowest_axis = min(a.get_window_extent().y0 for a in axes.flat)
        label_room = lowest_axis - lb.y1
        print(f"shared legend {lb.x0:.0f},{lb.y0:.0f}..{lb.x1:.0f},{lb.y1:.0f} of {canvas_w:.0f}x{canvas_h:.0f} "
              f"{'✅ inside' if lb.x0 >= 0 and lb.x1 <= canvas_w and lb.y0 >= 0 else '⚠️ OFF-CANVAS'}; "
              f"overlaps panels {clash or 'none'}; {label_room:.0f} px left for the bottom tick labels "
              + ("✅" if label_room > 18 else "⚠️ TOO TIGHT — tick labels will be clipped"))
    print(f"in-panel legends: eval panel {'has' if eval_panel.get_legend() else 'has no'} legend "
          f"(expected: none — it lives at the bottom of the figure)")
    print(f"wrote {args.out}")
    print(f"metric lines: {p['n']}  evals: {n_eval}  best-model rewards: {len(p['best'])}")
    if p.get("note"):
        print("⚠️ ", p["note"])
    print("latest eval per task:", {t: round(p["evals"][t][n_eval - 1], 1) for t in labels} if n_eval else "none yet")
    print("latest avg over tasks:", round(avg[-1], 2) if avg else "n/a", "| best:", round(max(p["best"]), 2) if p["best"] else "n/a")
    for key in ("fb_diag", "fb_offdiag", "M1", "orth_loss", qkey or "q"):
        s = series(p, key)
        if s:
            print(f"  {key:18s} last = {s[-1]:.4g}")


if __name__ == "__main__":
    main()
