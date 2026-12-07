#!/usr/bin/env python
"""Turn the renderer's _success_*.json files into a table of WHICH episodes actually lifted.

The eval clips are one per held-out episode, and every panel in them is labelled SUCCESS / no success by the
env's own predicate (`src/environment.py:547`, `:550` for lift; `:810-811` for reach). This prints, per cell, the
episode indices each method succeeded on, so you know which mp4 to open.

  cd /home/charles/Robotic-Arm-FB-CPR
  .venv/bin/python temp/latent_video_success.py [renders/latent_round5 ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys

ORDER = ["search", "search_mean_z", "seq_best", "seq_mu", "reward", "goal"]
LABEL = {"search": "single-z search", "search_mean_z": "single pop-mean", "seq_best": "per-step best",
         "seq_mu": "per-step pop-mean", "reward": "reward_inference", "goal": "goal_inference"}


def main() -> None:
    roots = sys.argv[1:] or ["renders/latent_round5"]
    for root in roots:
        files = sorted(glob.glob(os.path.join(root, "**", "_success_*.json"), recursive=True))
        if not files:
            print(f"no _success_*.json under {root} (render the clips first)")
            continue
        print(f"# {root}: {len(files)} cells")
        print(f"{'checkpoint':13s} {'task':15s} " + " ".join(f"{LABEL[m][:14]:>15s}" for m in ORDER))
        tot = dict.fromkeys(ORDER, 0)
        eps = 0
        for f in files:
            try:
                with open(f) as fh:
                    d = json.load(fh)
            except (OSError, ValueError) as exc:
                print(f"  skipping {f}: {exc}")
                continue
            eps = int(d["episodes"])
            hits = d["success_episodes"]
            row = []
            for m in ORDER:
                idx = hits.get(m, [])
                tot[m] += len(idx)
                row.append(",".join(str(i) for i in idx) if idx else "-")
            print(f"{d['ckpt']:13s} {d['task']:15s} " + " ".join(f"{c:>15s}" for c in row))
        print(f"\nsuccessful episodes per method (out of {eps} episodes x {len(files)} cells):",
              {LABEL[m]: tot[m] for m in ORDER})
        print("clip names: <task>/r5_eval_ep<N>_<ckpt>.mp4")


if __name__ == "__main__":
    main()
