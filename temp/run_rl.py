"""
One-off driver around src/train.py (kept in temp/ per AGENTS.md).

Lets me run the repo's normal SB3 pipeline without editing the CONFIG dict by hand:
the repo reads CONFIG as a module-level dict, so we mutate it after import and recompute
the derived keys (RUN_NAME / MODEL_PATH / STATS_PATH) exactly like train.py does.

Must be launched with CWD == src/ (environment.py resolves "../simulation/scene.xml"
against the working directory), e.g.

    cd src && MUJOCO_GL=egl WANDB_MODE=disabled ../.venv/bin/python ../temp/run_rl.py --timesteps 2000
    cd src && MUJOCO_GL=egl WANDB_MODE=disabled ../.venv/bin/python ../temp/run_rl.py --render-only --episodes 5
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
SRC_DIR = os.path.join(SRC, "src")
sys.path.insert(0, SRC_DIR)

# pyrightconfig.json only gives src/ and src/2d_robotic_arm/ extraPaths, so static analysis still
# resolves "environment" to src/environment.py and cannot see train.py from here. Runtime is fine:
# this script is always launched with CWD == src/ and the sys.path shim above.
import train  # noqa: E402  # pyright: ignore[reportMissingImports]


def apply_overrides(cfg: dict, args: argparse.Namespace) -> None:
    cfg["DEBUG"] = args.debug
    cfg["EVAL"] = False
    cfg["TASK"] = args.task
    cfg["ALGO"] = args.algo
    cfg["CONTROL_MODE"] = args.control_mode
    cfg["FORCED_CUBE_POSITION"] = args.forced_cube_pos
    cfg["LOAD_CHECKPOINT"] = args.load_checkpoint

    if args.timesteps is not None:
        cfg["DEBUG_TIMESTEPS"] = args.timesteps if args.debug else cfg["DEBUG_TIMESTEPS"]
        cfg["TOTAL_TIMESTEPS"] = args.timesteps if not args.debug else cfg["TOTAL_TIMESTEPS"]
    if args.rolling_checkpoint is not None:
        # Crash resilience without violating "only final + best on disk": checkpoint often, but
        # RollingCheckpointWithStats deletes every older intermediate as a new one lands, and
        # clean_intermediate_checkpoints() removes the survivor once learn() returns. Peak extra
        # footprint during the run: one .zip (13 MB) + one stats .pkl.
        cfg["SAVE_FREQ"] = args.rolling_checkpoint
    elif args.no_per_step_checkpoints:
        # The user wants only the final model (models/<algo>_so101_<task>.zip, written at the end of
        # train_agent) plus the best model (EvalCallback best_model/best_model.zip). SB3's
        # CheckpointWithStatsCallback fires on `n_calls % save_freq == 0`, so pushing save_freq past
        # the horizon disables it without touching src/train.py. 0 would be a ZeroDivisionError.
        horizon = args.timesteps or cfg["TOTAL_TIMESTEPS"]
        cfg["SAVE_FREQ"] = horizon + 1_000_000
    elif args.save_freq is not None:
        cfg["SAVE_FREQ"] = args.save_freq
    if args.eval_freq is not None:
        cfg["EVAL_FREQ"] = args.eval_freq
    if args.dataset_save_freq is not None:
        cfg["DATASET_SAVE_FREQ"] = args.dataset_save_freq
        cfg["DEBUG_DATASET_SAVE_FREQ"] = args.dataset_save_freq

    if args.dataset_dir is not None:
        # DataCollectorCallback writes to os.path.join(CONFIG["DATASET_DIR"], CONFIG["TASK"]) (src/train.py:378),
        # and chunk_id restarts at 0 in every process (src/train.py:153) -> a second collection pointed at the
        # same directory silently overwrites chunk 0..n. Separate dirs per collection run.
        cfg["DATASET_DIR"] = args.dataset_dir

    # train.py computes these three at import time; recompute after the override.
    # --model-label is what makes concurrent runs of the same task safe: without it MODEL_PATH and
    # STATS_PATH are deterministic (src/train.py:56-57 -> ../models/tqc_so101_lift.zip and
    # vec_normalize_lift.pkl), so a second lift run silently overwrites the first one's final model.
    suffix = f"_{args.model_label}" if args.model_label else ""
    cfg["RUN_NAME"] = f"{cfg['ALGO']}_{cfg['CONTROL_MODE']}_{cfg['TASK']}{suffix}"
    cfg["MODEL_PATH"] = os.path.join(cfg["CHECKPOINT_DIR"], f"{cfg['ALGO'].lower()}_so101_{cfg['TASK']}{suffix}.zip")
    cfg["STATS_PATH"] = os.path.join(cfg["CHECKPOINT_DIR"], f"vec_normalize_{cfg['TASK']}{suffix}.pkl")


class RollingCheckpointWithStats(train.CheckpointWithStatsCallback):
    """CheckpointWithStatsCallback (src/train.py:180) but only the newest intermediate survives.

    src/train.py writes <save_path>/rl_model_<N>_steps.zip and <save_path>/vecnormalize_<N>_steps.pkl
    every save_freq steps; here everything except the newest `keep` pairs is unlinked right after each save.
    """

    def __init__(self, *args, keep: int = 1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.keep = max(1, keep)

    def _on_step(self) -> bool:
        keep_going = super()._on_step()
        removed = prune_intermediate_checkpoints(self.save_path, self.name_prefix, self.keep)
        if removed and self.verbose > 0:
            print(f"🧹 pruned {removed} older intermediate checkpoint(s); kept newest {self.keep}")
        return keep_going


def prune_intermediate_checkpoints(save_path: str, name_prefix: str = "rl_model", keep: int = 1) -> int:
    """Delete all but the newest `keep` rl_model_<N>_steps.* / vecnormalize_<N>_steps.pkl pairs.

    keep == 0 deletes every pair (used at end of run). Note that a plain slice would be wrong there:
    `sorted(hits)[:-0]` is empty in Python, so the zero case is handled explicitly.
    Ordered by the timestep embedded in the file name (not mtime) so a clock or NFS skew cannot
    make us delete the newest save. Returns the number of files removed.
    """
    import re

    pat = re.compile(rf"^({name_prefix}|vecnormalize)_(\d+)_steps(\.zip|\.pkl)$")
    try:
        names = os.listdir(save_path)
    except OSError:
        return 0
    hits: dict[int, list[str]] = {}
    for name in names:
        m = pat.match(name)
        if m:
            hits.setdefault(int(m.group(2)), []).append(name)
    ordered = sorted(hits)
    if keep <= 0:
        doomed = [n for steps in ordered for n in hits[steps]]
    else:
        doomed = [n for steps in ordered[:-keep] for n in hits[steps]]
    for name in doomed:
        try:
            os.remove(os.path.join(save_path, name))
        except OSError as exc:
            print(f"⚠️  could not delete stale checkpoint {name}: {exc}")
    return len(doomed)


def checkpoint_base(cfg: dict) -> str:
    """CONFIG["LOG_DIR"] resolved: CWD-relative ("./models", always run with CWD == src/), so
    src/models/<run_id>/ — NOT the repo-root models/ where the finals live."""
    return os.path.abspath(os.path.join(os.getcwd(), cfg["LOG_DIR"]))


def clean_intermediate_checkpoints(cfg: dict, keep: int = 0, run_dirs: list[str] | None = None) -> int:
    """After training: drop intermediate checkpoints under <LOG_DIR>/<run_id>/ so the end state is
    exactly the final model (models/) plus EvalCallback's best_model/, as the operator asked for.

    Audit R4: pass `run_dirs` (the single run dir THIS process created, snapshot-diffed in main()) and
    ONLY that directory is pruned. The old behaviour scanned every run dir under src/models/, so the
    first of five concurrent sweep runs to finish deleted the other four still-running runs' rolling
    checkpoints. If `run_dirs` does not name exactly one directory, delete NOTHING (safe default)
    rather than falling back to scanning everything. `run_dirs=None` keeps the legacy scan-all
    behaviour for any external caller; main() always passes the scoped list.
    """
    base = checkpoint_base(cfg)
    if not os.path.isdir(base):
        print(f"⚠️  checkpoint dir {base} does not exist; nothing to clean")
        return 0
    if run_dirs is not None:
        if len(run_dirs) != 1:
            print(f"⚠️  scoped cleanup skipped: expected exactly 1 new run dir in {base}, "
                  f"found {len(run_dirs)} {list(run_dirs)}; deleting nothing (audit R4)")
            return 0
        entries = list(run_dirs)
    else:
        try:
            entries = sorted(os.listdir(base))
        except OSError as exc:
            print(f"⚠️  cannot list {base}: {exc}")
            return 0
    total = 0
    for entry in entries:
        run_dir = entry if os.path.isabs(entry) else os.path.join(base, entry)
        if os.path.isdir(run_dir):
            total += prune_intermediate_checkpoints(run_dir, keep=keep)
    return total


def collect_videos(out_dir: str) -> None:
    """train.evaluate() writes {task}_{mode}_{ep}.mp4 into the CWD (src/); move them to out_dir."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        moved = []
        for name in sorted(os.listdir(".")):
            if name.endswith(".mp4") and name.startswith(train.CONFIG["TASK"] + "_"):
                shutil.move(name, os.path.join(out_dir, name))
                moved.append(os.path.join(out_dir, name))
    except OSError as exc:
        print(f"⚠️  could not move rendered videos into {out_dir}: {exc}")
        return
    for p in moved:
        print(f"🎬 {p}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default=train.CONFIG["TASK"], choices=["lift", "reach"])
    p.add_argument("--algo", default=train.CONFIG["ALGO"], choices=["SAC", "TQC", "PPO", "CrossQ"])
    p.add_argument("--control-mode", default=train.CONFIG["CONTROL_MODE"],
                   choices=["delta_end_effector", "delta_joint_position"])
    p.add_argument("--forced-cube-pos", type=int, default=train.CONFIG["FORCED_CUBE_POSITION"],
                   help="-1 random, else 0 center / 1 left / 2 right / 3 far left / 4 far right")
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--debug", action="store_true", help="use the DEBUG_* hyperparameters")
    p.add_argument("--save-freq", type=int, default=None)
    p.add_argument("--no-per-step-checkpoints", action="store_true",
                   help="keep only the final model + EvalCallback best_model; no rl_model_<N>_steps dumps")
    p.add_argument("--rolling-checkpoint", type=int, default=None, metavar="SAVE_FREQ",
                   help="checkpoint every SAVE_FREQ steps but keep only the newest one during the run "
                        "(crash resilience); it is deleted at the end so final + best is all that survives")
    p.add_argument("--model-label", default="", metavar="SUFFIX",
                   help="suffix on RUN_NAME / MODEL_PATH / STATS_PATH (e.g. center -> "
                        "../models/tqc_so101_lift_center.zip); required when running the same task twice at once")
    p.add_argument("--dataset-dir", default=None,
                   help="override CONFIG['DATASET_DIR'] (e.g. a NAS path) for the rollout chunks")
    p.add_argument("--eval-freq", type=int, default=None)
    p.add_argument("--dataset-save-freq", type=int, default=None)
    p.add_argument("--load-checkpoint", action="store_true")
    p.add_argument("--render-only", action="store_true", help="skip training, just render the saved policy")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--eval-type", default="True", help="True | hold | hoist | prehoist")
    p.add_argument("--video-dir", default=os.path.join(SRC, "renders"))
    args = p.parse_args()

    apply_overrides(train.CONFIG, args)
    cfg = train.CONFIG
    print(json.dumps({k: cfg[k] for k in ("TASK", "ALGO", "CONTROL_MODE", "DEBUG", "TOTAL_TIMESTEPS",
                                          "DEBUG_TIMESTEPS", "SAVE_FREQ", "EVAL_FREQ", "FORCED_CUBE_POSITION",
                                          "DATASET_SAVE_FREQ", "RUN_NAME", "MODEL_PATH", "STATS_PATH")}, indent=2))

    if args.render_only:
        eval_type: bool | str = True if args.eval_type == "True" else args.eval_type
        t0 = time.time()
        train.evaluate(episodes=args.episodes, evaluate_type=eval_type)
        print(f"⏱  render wall time {time.time() - t0:.1f}s")
        collect_videos(args.video_dir)
        return

    if args.rolling_checkpoint is not None:
        # train_agent() constructs CheckpointWithStatsCallback by module-global name (src/train.py:373),
        # so rebinding the global is enough to get the rolling variant without touching src/.
        train.CheckpointWithStatsCallback = lambda *a, **kw: RollingCheckpointWithStats(
            *a, keep=1, **kw)

    # Audit R4: snapshot the run-dir listing BEFORE training so post-run cleanup can be scoped to the
    # single dir this process created (concurrent sweep runs share src/models/).
    log_base = checkpoint_base(cfg)
    try:
        run_dirs_before = set(os.listdir(log_base))
    except OSError:
        run_dirs_before = set()

    t0 = time.time()
    train.test_environment_structure()
    train.train_agent()
    dt = time.time() - t0
    if args.rolling_checkpoint is not None:
        try:
            new_run_dirs = [e for e in os.listdir(log_base) if e not in run_dirs_before]
        except OSError as exc:
            print(f"⚠️  cannot list {log_base} after training ({exc}); skipping scoped cleanup")
            new_run_dirs = []
        removed = clean_intermediate_checkpoints(cfg, run_dirs=new_run_dirs)
        if len(new_run_dirs) == 1:
            print(f"🧹 removed {removed} intermediate checkpoint file(s) — final + best_model only remain")
        else:
            print("⚠️  scoped cleanup deleted nothing (see warning above); "
                  "intermediate checkpoints of this run may remain in its run dir")
    n = cfg["DEBUG_TIMESTEPS"] if cfg["DEBUG"] else cfg["TOTAL_TIMESTEPS"]
    print(f"⏱  {n} steps in {dt:.1f}s  ->  {n / dt:.1f} steps/s  (1.5M steps ≈ {1_500_000 / (n / dt) / 3600:.2f} h)")


if __name__ == "__main__":
    main()
