# AGENTS.md — Robotic-Arm-FB-CPR

Guidance for AI agents working in this repository. Read this before editing or running anything.

## What this repo is

Research code for **FB-CPR (Forward-Backward Learning with Conditional Policy Regularization, from the
`metamotivo` package)** plus classic **SB3** RL, evaluated on a simulated **SO-101** robot arm (MuJoCo +
`mink`) doing two tasks: **lift** (hoist a cube) and **reach**. There is also a standalone **2-D
PyMunk/Pygame toy arm** (`src/2d_robotic_arm/`) used to prototype the FB pipeline.

There is no package, no build system, no CI and no test suite. Everything is flat scripts.

**Out of scope for the operator right now:** `tdmpc_square/` (vendored TD-MPC2 + Hydra) and `metaworld_fb/`
(FB on Meta-World v3). Both are kept in the tree but are not being used or maintained — do not spend effort
there, and do not "helpfully" modernise them. A short status note for each is at the bottom.

## Layout

| Path | What it is |
| --- | --- |
| `src/environment.py` | The main env: `SO101BaseEnv` (13), `SO101LiftEnv` (407), `SO101ReachEnv` (745), `SO101FBEnv` (928). MuJoCo + `mink` IK. ~1020 lines — the heart of the repo. |
| `src/train.py` | SB3 RL (SAC/TQC/PPO/CrossQ) on the SO-101 envs. Also collects the offline datasets FB trains on. `CONFIG` dict at `:24`. |
| `src/merge_chunks.py` | Merges `{task}_chunk_*.npz` → `{task}_merged.npz`. |
| `src/fb_train.py` | Offline **FB** training on the merged `.npz` rollouts — plain `metamotivo.fb.FBAgent`, **not** FB-CPR. `TrainConfig` + `tyro.cli`; the model config is a hand-written copy of metamotivo's reference (see "FB and FB-CPR training"). FB-CPR lives in `temp/fb_cpr_train.py`. |
| `src/train_rnd.py`, `src/eval_rnd.py` | CleanRL-style PPO+RND against the **2-D** arm. Stale — see Known breakage. |
| `src/2d_robotic_arm/` | Independent 2-D PyMunk arm: `environment.py` (`RobotArmEnv`:131, `PIDController`:72), `generate_dataset.py`, `preprocess_dataset.py`, `fb_train_robotic_arm.py`. |
| `src/latent_search/` | Latent (z) search over the trained FB / FB-CPR checkpoints, extracted read-only from `~/crossembodiment` (vendored copies + `PROVENANCE.sha`). `so101_latent_search.py` (one z per episode, ES/CEM/random) and `so101_seq_search.py` (one z per timestep, BFM-Track's LSO) score `1 - mean_t cos(B(s_t), B(g_t))` against the cached expert trajectories; `README.md` holds the measured results and gotchas. Run from `src/`, `MUJOCO_GL=egl`; the operator wants it on **GPU 2** (the repo's own training GPU), not a teammate's. See "Latent-search rounds". |
| `simulation/` | SO-101 MuJoCo/URDF assets. `scene.xml` is the model every 3-D env loads. |
| `data/` | Only `data/2d_robotic_arm/means_and_stds.json` is committed. The SO-101 datasets are now on the NAS (`/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data`, 8.8 GB); local `data/` is down to 2.1 MB plus an empty leftover `data/lift/`. |
| `temp/` | Scratch area, but since 2026-12-05 it holds the **drivers that actually run this repo** (`run_rl.py`, `pos_sweep.sh`, `fb_run_v2.sh`, `fbcpr_run.sh`, `plot_fb.py`, watchers) plus `fb_prep_plan.md`, the FB/FB-CPR transfer plan. Old IK/wandb probes are still here and are reference only. |
| `tdmpc_square/`, `metaworld_fb/` | Out of scope (see above). |

## Environment setup (already done — `.venv` exists)

```bash
cd /home/charles/Robotic-Arm-FB-CPR
uv venv .venv --python 3.12
uv pip install -p .venv/bin/python -r requirements.txt
```

Always use `.venv/bin/python` (or run inside `src/` with `../.venv/bin/python`). The `.venv` has **no `pip`
inside it** (uv-created) — inspect with `uv pip list -p .venv/bin/python`.

`requirements.txt` is **not** complete. These are imported by code but absent from it (installed): `sb3_contrib`
(`src/train.py:11`), `gymnasium`, `wandb`, `tyro`, `tqdm`, `termcolor`, `pandas`, `scipy`, `matplotlib`, and
**`rich`**. `rich` is not cosmetic: `model.learn(..., progress_bar=True)` (`src/train.py:395-397`) dies with
`ImportError: You must install tqdm and rich in order to use the progress bar` before a single env step.
`tqdm` is listed, `rich` never was; `rich==15.0.0` is installed now, `requirements.txt` is still not updated.

Notes:

- The `humenv` extra at `requirements.txt:5` (`metamotivo[huggingface,humenv]`) pulls a slow git C++ build
  and **nothing here imports humenv**; it also drags in `dm-control`. It installed fine, but prefer
  `metamotivo[huggingface]` if you rebuild the env.
- `wandb` is initialised by default (`use_wandb: True` in both FB trainers). With no W&B login a run dies
  with `wandb.errors.errors.UsageError: No API key configured` — use `WANDB_MODE=offline` /
  `WANDB_MODE=disabled`, or `--no-use-wandb`, rather than editing scripts. Tyro 1.0.17 **rejects
  `--use-wandb False`** (`Unrecognized options: False`, exit 2), and `--eval-tasks` likewise takes one
  space-separated list — repeated `--eval-task` flags are unrecognized too.
- MuJoCo rendering: `mujoco.viewer.launch_passive` (`src/environment.py:287`) needs a display. Headless:
  `render_mode=None` needs no GL (verified); `MUJOCO_GL=egl` works for offscreen `mujoco.Renderer`
  (verified) **and** for `render_mode="rgb_array"`, where `env.render()` returns `(480, 640, 3)` uint8 —
  verified 2026-12-05 to be enough for `src/train.py:evaluate()` to write eval mp4s with no display. The one
  path that still needs a display is `evaluate(only_visualize=True)`, which switches to
  `render_mode="human"` (`src/train.py:417`). **`MUJOCO_GL=osmesa` breaks `import mujoco` itself**
  on this box (`AttributeError: 'NoneType' object has no attribute 'glGetError'` — no libOSMesa).
- The 2-D arm uses pygame; headless runs need `SDL_VIDEODRIVER=dummy`.

## THE #1 GOTCHA: CWD-relative paths and flat imports

XML/data paths are written relative to the **working directory**, not the file. Wrong CWD gives
`does not exist` errors from MuJoCo/NumPy, not Python import errors.

| Code | Path literal | Required CWD |
| --- | --- | --- |
| `src/environment.py:22` | `../simulation/scene.xml` | `src/` |
| `src/train.py:35-37` | `CHECKPOINT_DIR "../models"`, `LOG_DIR "./models"`, `DATASET_DIR "../data"` | `src/` — **and they split**: final `tqc_so101_<task>.zip` + `vec_normalize_<task>.pkl` land in repo-root `models/`, but the per-run checkpoints, `best_model/` and `eval_logs/evaluations.npz` land in **`src/models/<run_id>/`** (1.3 GB for two 500k runs, 102 MB for five 1 M runs when `temp/run_rl.py --rolling-checkpoint` is used), datasets in repo-root `data/<task>/` unless `--dataset-dir` points at the NAS |
| `src/train.py:451,472` | `video_path = f"{CONFIG['TASK']}_{desc_str}_{ep}.mp4"`, `imageio.mimsave(video_path, …)` | `src/` ⇒ eval/render videos pile up **in `src/`**, not in `../renders` |
| `src/merge_chunks.py:56-58` | `../data/lift` → `../data` | `src/` |
| `src/fb_train.py:261` | `dataset_root: "../../../fb_data"` | not valid from `src/` — always pass `--dataset-root` |
| `src/2d_robotic_arm/*` | `../data/...` | `src/2d_robotic_arm/` |

`src/*.py` also use **flat imports** (`from environment import SO101LiftEnv`), so they must be run from
inside `src/`, never as `python -m src.train`.

**Two modules are both named `environment.py`** (`src/environment.py` = SO-101 MuJoCo;
`src/2d_robotic_arm/environment.py` = 2-D PyMunk). At runtime the script's own directory wins, which is why
`src/2d_robotic_arm/*.py` see `RobotArmEnv` while `src/*.py` see `SO101*Env`. Static analysis gets this wrong
unless `pyrightconfig.json` keeps a per-directory `extraPaths` — that file exists now; keep its
`executionEnvironments` if you edit it, otherwise the 2-D scripts light up with phantom
`"RobotArmEnv" is unknown import symbol` errors.

## Run commands

```bash
# 1. SB3 baseline + dataset collection. Either edit the CONFIG dict at src/train.py:24
#    (TASK "lift"|"reach", ALGO SAC|TQC|PPO|CrossQ, CONTROL_MODE, EVAL, FORCED_CUBE_POSITION 0-4)
cd src && python train.py
#    ...or, in practice, use the driver so CONFIG is never edited:
cd src && ../.venv/bin/python ../temp/run_rl.py --task lift --timesteps 1000000 \
    --model-label center --forced-cube-pos 0 --dataset-dir /mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/coll_center \
    --eval-freq 10000 --rolling-checkpoint 100000      # needs CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline

# 2. Merge rollout chunks into the file FB reads
cd src && python merge_chunks.py --task lift --input_dir ../data/lift --output_dir ../data

# 3. FB (tyro: flags are dashed, e.g. --dataset-root, --num-train-steps, --eval-tasks;
#    booleans are --flag / --no-flag, NOT "--flag False"; --eval-tasks takes one space-separated list)
cd src && python fb_train.py --dataset-root ../data --device cuda
#    In practice: temp/fb_run_v2.sh (offline FB) and temp/fbcpr_run.sh (FB-CPR), both GPU-2 pinned.

# 4. 2-D toy arm pipeline (independent of the SO-101 code)
cd src/2d_robotic_arm && python generate_dataset.py      # then preprocess_dataset.py, then fb_train_robotic_arm.py
```

Dataset layout `src/fb_train.py` expects (`CUBE_POSITIONS` at `:85`, `load_data` at `:107`, its inner
`load_one` at `:115`, position loop at `:200`):

```text
<dataset_root>/center/lift_merged.npz  <dataset_root>/left/lift_merged.npz   (+ right, farleft, farright)
<dataset_root>/reach_merged.npz
```

What is actually on disk right now — `$NAS/data/fb/` where
`$NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr` — is exactly that tree: `reach_merged.npz` (500 000 rows)
and one 1 000 000-row `lift_merged.npz` (~767 MB) per position, produced by `temp/pos_sweep.sh`
(`merge_chunks.py --input_dir $NAS/data/coll_<pos>/lift --output_dir $NAS/data/fb/<pos>`).

Missing files only print `⚠️ SKIPPING missing path`, so a run can silently train on far less data than
intended — grep the log for that warning; `load_data` also prints `⚠️ N of 5 lift position sets are missing`
and `init_replay_buffer` raises a `ValueError` if nothing was found at all. A correctly loaded 6-set buffer
reports `✅ Buffer ready with 5469987 transitions.`

### Drivers in `temp/` (these are what actually get run)

- `run_rl.py` — SB3 launcher that overrides `train.CONFIG` from argv instead of editing `src/train.py`:
  `--task/--algo/--timesteps/--eval-freq/--forced-cube-pos/--model-label/--dataset-dir/--rolling-checkpoint
  FREQ/--no-per-step-checkpoints/--render-only`. `--model-label` is what makes concurrent same-task runs safe
  (`src/train.py:56-57` names are deterministic), `--rolling-checkpoint` monkeypatches
  `train.CheckpointWithStatsCallback` to keep one intermediate checkpoint and delete it at the end.
- `pos_sweep.sh` — five concurrent forced-position 1 M lift collections (`--forced-cube-pos 0..4`), each
  followed by merge → plot → 20-episode probe → 4 rendered clips; waits on a `.done` marker file, then
  archives to the NAS.
- `success_probe.py` — N deterministic episodes scored by the env's own predicates (`--model-label`,
  `--forced-cube-pos`, `--render`, `--label`).
- `plot_rewards.py` — TensorBoard scalars + `evaluations.npz` → `renders/<task>_training_rewards.png`
  (pass `--run-id` whenever more than one run shares `src/runs/`).
- `plot_fb.py` — parses the **text logs** of `src/fb_train.py` and `temp/fb_cpr_train.py` into
  `renders/fb_offline_training.png` / `renders/fb_cpr_training.png` (`--log`, `--out`, `--log-every`,
  `--eval-every`, `--cap-hours`); needs no wandb. No checkpoint step field exists, so `--eval-every` must
  match the driver that produced the log.
- `fb_run_v2.sh` (offline FB, `FB_STEPS` / `FB_MAX_HOURS`), `fbcpr_run.sh` (FB-CPR via `fb_cpr_train.py`, then
  copies the log to `logs/fb_cpr.log` so `plot_fb.py` always has the current file), `fb_cpr_train.py` (the
  offline FB-CPR trainer), `fb_queue.sh` (older: waited for the sweep, then FB; FB-CPR behind `RUN_CPR=1`).
- `status_sweep.sh` (one-shot snapshot) and `health_watch{,_sweep,_fb,_fb_v2}.sh` (silent unless something is
  wrong; 20-min snapshots; `exit 2` wakes the agent session).
- `fb_prep_plan.md` — the FB / FB-CPR transfer plan, including the verified `metamotivo` API contract (§A-H)
  and the reference-config comparison (§I). It is the document to read before touching FB code.

Probes and drivers belong in `temp/`, never in `src/`. **Never edit a bash script while bash is running it**
(bash reads by byte offset) — extend by writing a new file.

### Rollout chunks written by `src/train.py` (`DatasetCollector._save_chunk`, `:152`)

- Names are `<DATASET_DIR>/<task>/{task}_chunk_{n}.npz` (`:156`, single counter) and `chunk_id` restarts at **0 in
  every process** — a second collection run pointed at the same directory **silently overwrites** chunk 0…n.
  Move or delete the old chunks before re-collecting.
- Keys/shapes measured on a 2026-12-05 500k TQC run (one chunk = 50 000 steps): `observation (50000, 65)`,
  `action (50000, 7)`, `reward (50000,)`, `terminated (50000,)`, `physics (50000, 38)`,
  `raw_motor_ctrl (50000, 6)`, `task_ids`, `episode_ids`, `cube_focus_idxs`, `cube_pos_idxs`. `observation`
  is 65-dim because `train.py` builds every env with `fb_train=True`, and there is **no `truncated` key**.
- **Row semantics (fixed in the consumer, 2026-12-05):** `DatasetCollector._on_step` (`src/train.py:104-141`)
  writes, inside one `env.step(a_t)`, the *post-step* `info["fb_obs"]`/`info["physics"]` **and** `a_t`, so stored
  row `t` = `(s_{t+1}, a_t, r(s_t,a_t))` — the action and reward in a row describe the transition that **led
  into** that row's observation, not the one leaving it. Any consumer that pairs consecutive rows must read
  `action[t+1]`/`reward[t+1]`; `src/fb_train.py:load_one()` now does (measured corroboration: per-joint max
  `|corr(qpos[t+1]-qpos[t], a)|` 0.335 with `action[t+1]` vs 0.186 with `action[t]`). FB-CPR's expert rows in
  `temp/fb_cpr_train.py` are written in the FB-correct convention instead.
- Volume: 500k steps → 10 chunks, 300–365 MB per task.

## Environment / API conventions

- Env flags change observation dims: `fb_train=True` → 65-dim obs; `fb_train=False` → 53 (lift,
  `src/environment.py:426-429`) or 35 (reach, `:756-759`). **Action dim is set by control mode, not task**:
  `actions_dims = 7 if self.control_mode == 1 else 6` (`:430`, `:759`, `:950`), i.e. 6 for
  `delta_joint_position`, 7 for `delta_end_effector` (verified by instantiation). Agent input dims must
  match the flag used. **The saved SB3 policies are `fb_train=False` models**: `TQC.load` on
  `models/tqc_so101_lift.zip` reports `observation_space (53,)`, and both envs expose the 65-dim FB state as
  `info["fb_obs"]` in that mode (`_get_obs_info` at `:472` lift / `:791` reach) — which is how
  `temp/fb_cpr_train.py` rolls them as FB-CPR experts.
- Constructor signatures: `SO101LiftEnv(render_mode, reward_type, control_mode, fb_train, evaluate,
  forced_cube_pos_idx, forced_cube_focus_idx)` (`:408`); `SO101ReachEnv(…, forced_cube_pos_idx)` (`:746`);
  `control_mode ∈ ("delta_joint_position", "delta_end_effector")` (`:55-58`). The 2-D env is a different API
  entirely: `RobotArmEnv(render)` (`src/2d_robotic_arm/environment.py:153`), not a `gymnasium.Env`.
- Constructor signatures: `SO101LiftEnv(render_mode, reward_type, control_mode, fb_train, evaluate,
  forced_cube_pos_idx, forced_cube_focus_idx)` (`:408`); `SO101ReachEnv(…, forced_cube_pos_idx)` (`:746`);
  `control_mode ∈ ("delta_joint_position", "delta_end_effector")` (`:55-58`). The 2-D env is a different API
  entirely: `RobotArmEnv(render)` (`src/2d_robotic_arm/environment.py:153`), not a `gymnasium.Env`.
- Cube positions are indexed `["center","left","right","farleft","farright"]` (`src/fb_train.py:85`);
  `FORCED_CUBE_POSITION` in `src/train.py:28` uses the same order. Eval-task names (`lift_far_left` → 3,
  `lift_far_right` → 4, unknown → `-1`) are resolved by `resolve_target_pos_idx` at `src/fb_train.py:89`.
  **Spelling differs between the two trainers**: `fb_train.py` uses `lift_far_left`, while
  `temp/fb_cpr_train.py`'s eval names print `lift_farleft` — normalise task labels before comparing or
  plotting two logs together.
- Config styles differ per subsystem — match the one already in the file you touch: a plain `CONFIG` dict
  (`src/train.py`) or `@dataclass` + `tyro.cli` (`src/fb_train.py`, `src/train_rnd.py`).
- `src/environment.py` hard-codes joint start pose, table height and cube spawn height to match the XML
  (`:69-82`); changing `simulation/scene.xml` silently changes reward/termination behaviour.
- `src/train.py:478` runs `test_environment_structure()` (def at `:269`) on every launch before training starts.

## Static analysis

`pyrightconfig.json` (repo root) is the only lint/type config: it points pyright at `.venv`
(`venvPath`/`venv`), sets `stubPath: "typings"`, and sets per-directory `extraPaths` for `src/` and
`src/2d_robotic_arm/` (see the `environment.py` collision above); it excludes `.venv`, `tdmpc_square`,
`metaworld_fb`.

A `{"root": "temp", "extraPaths": ["../src"]}` entry was added to `pyrightconfig.json` on 2026-12-05, but a
running pyright server does not resolve a `sys.path.insert` shim from it, so `temp/` scripts that import
`environment`/`train` still need `# pyright: ignore[reportMissingImports]` on the import — the same
convention as `src/train_rnd.py:21`.

**`typings/mujoco.pyi` matters.** `mujoco` 4.1.0 ships no `py.typed` and no stubs — its whole API comes from
compiled bindings (`mujoco._functions`, `_constants`, `_enums`) — so a type checker resolves `import mujoco`
to an almost empty module and flagged every `mujoco.X` access (`MjModel`, `mj_name2id`, `mjtObj`,
`mj_step`, …) as an unknown attribute: 45 findings in `src/environment.py` alone. The permissive
module-level `__getattr__(name) -> Any` stub removes all of them while keeping checks on our own code. If
that file is deleted or `stubPath` is dropped, expect ~45 phantom errors to return.

Expect some noise, and do not chase it:

- `metamotivo`'s `DictBuffer.sample()` is annotated `Dict[str, Tensor]` although FB buffers nest the `next`
  transitions, so `batch["next"]["observation"]` needs a `cast(dict, …)` (done in both FB trainers).
- Pre-existing `I001` / `E402` import-block findings exist throughout `src/fb_train.py`,
  `src/2d_robotic_arm/fb_train_robotic_arm.py` and `src/train_rnd.py` (both files do
  `EVAL = False` / `DEVICE = …` **between** imports). Don't "clean up" imports in those files unless asked —
  it produces large diffs.
- ast-grep `unchecked-throwing-call-python` fires on most throwing calls — in `src/train.py` the
  `os.makedirs` sites (`:102`, `:191`, `:404`), `wandb.init` (`:292`) and `model.learn` (`:395`); also
  `src/train_rnd.py:494,509`, `src/eval_rnd.py:53,60` and `src/merge_chunks.py:24,31,43` — and
  Semgrep flags `torch.load(..., allow_pickle=True)` in the 2-D dataset code
  (`src/2d_robotic_arm/generate_dataset.py:46,53`). Both are intentional here — these files are locally
  produced and a crash on missing data is the desired behaviour.
- `np.savez_compressed(filename, **data_to_save)` in `src/train.py:164` needs a scoped
  `# pyright: ignore[reportArgumentType]`: numpy's stubs declare `savez_compressed(file, *arrays,
  allow_pickle=…)`, so named-array kwargs look wrong even though the keys are exactly what
  `src/fb_train.py:load_data()` reads back.

## Known breakage

- `src/train_rnd.py` / `src/eval_rnd.py` are **stale beyond their imports**. The import was fixed (a
  `sys.path.insert` for `2d_robotic_arm` in both `src/train_rnd.py:21` and `src/eval_rnd.py:16`, with
  `# pyright: ignore` on the import since static analysis still resolves `environment` to
  `src/environment.py`), but `src/train_rnd.py:242` still constructs
  `RobotArmEnv(render_mode=None, reward_type="sparse", task="reach")` and wraps it in
  `gym.vector.SyncVectorEnv` (`:250`), while the 2-D env is `RobotArmEnv(render)` and not a gymnasium env.
  So the PPO+RND path cannot run against the current env without a wrapper — treat it as reference code.
  `src/eval_rnd.py:123` also hard-codes `RUN_FOLDER = "runs/a"`.
- `src/2d_robotic_arm/generate_dataset.py` had a `NameError`/`UnboundLocalError` in `do_episode_eval`; fixed
  today (see Changes). Its `__main__` block still has the `do_episode(...)` collection calls commented out
  (`:209-215`), so running the file does not generate a dataset until those are re-enabled.
- Generated artifacts are ignored: `.gitignore` covers `.venv`, `.idea`, `.git`, `.pi/`, `BREEZE`, `models/`,
  `logs/`, `outputs/`, `runs/`, `wandb/`, `__pycache__/`, `*.pyc`, and `data/*.{npz,pkl,pth,data}`. `models/`
  and `runs/` match at any depth, so `src/models/` and `src/runs/` are covered (checked with
  `git check-ignore`). **Two gaps still open (re-checked 2026-12-06 with `git check-ignore -v`, rc=1**): the
  `data/*.npz`-style patterns match only files directly in `data/`, so the chunk folders (`data/lift/` today;
  `data/reach/` earlier) are untracked but **not** ignored, and `renders/` (videos, plot PNGs) is not listed at
  all. `git status` therefore shows `?? AGENTS.md`, `?? data/lift/`, `?? renders/`. Still check it before
  committing.
- Disk is tight — `df -h /` is **100 % used with ~11 GB free** (re-checked 2026-12-06), but this repo is *not*
  the cause: `src/wandb` 2.0 GB (8 offline runs), `models/` 90 MB, `src/models` 102 MB, `logs/` 28 MB,
  `renders/` 5.2 MB, `data/` 2.1 MB, i.e. ~2.3 GB local. The bulk is elsewhere (`~/crossembodiment` 74 GB,
  `~/miniconda3` 7.8 GB, `~/Cross_Embodiment` 5.1 GB, `~/OXR` 5.0 GB, `/tmp/run_lab` 5.7 GB, `/tmp/audit3`
  5.4 GB) — do not delete those. Check `df -h` before pulling any extra stack (`torch` alone is ~3 GB). Old
  SB3 runs with default per-step checkpoints cost 1.3 GB each in `src/models/`; with
  `temp/run_rl.py --rolling-checkpoint` five 1 M runs cost 102 MB, and `models/` holds only final + best.

## What a default SB3 run actually costs and produces (measured 2026-12-05)

Two 500k-step TQC / `delta_end_effector` runs (reach, then lift) on `CUDA_VISIBLE_DEVICES=2`,
`MUJOCO_GL=egl`, `WANDB_MODE=offline`, `EVAL_FREQ` relaxed from 2 000 to 10 000:

- **Throughput**: 87.8 steps/s (reach, 5 694 s) and 98.2 steps/s (lift, 5 091 s); 50k-step windows are stable
  to ±0.7 steps/s for reach and ±4.9 for lift. A later 1 M lift rerun measured 86.6 steps/s, so the solo band
  is **87-98 steps/s**: **500k ≈ 85-95 min per task**, and the shipped
  `TOTAL_TIMESTEPS = 1_500_000` default is **≈4.2-4.8 h per task**. The 2 000-step `DEBUG` run takes ~24 s.
  One process, one GPU; TQC + a 1 M-transition buffer ≈ 3 GB VRAM (the box has 4× RTX PRO 6000, three of them
  often busy with other jobs — pin `CUDA_VISIBLE_DEVICES`).
- **EvalCallback numbers are not comparable to training curves**: with `LOAD_CHECKPOINT: False` the eval env
  gets a *fresh* `VecNormalize` (`training=False`, no stats), so `eval/mean_reward` is measured on
  un-normalized observations while training curves are normalized. Trust the final `evaluate()`/probe numbers.
- **`lift` dense reward rises without the curriculum ever advancing**: eval `ep_len` stayed pinned at
  `max_episode_steps = 200` for all 50 evals, and a 20-episode probe held the cube high at truncation 0/20
  times. The gate is `is_success = z_height_achieved and current_z > base_pos_world[2] + 0.05`
  (`src/environment.py:610`, inside `reset()` at `:607`), feeding `get_curriculum_probs` (`:385`); dense
  `_compute_reward` (`:539`) has no drop penalty, so a 1061-point episode (ceiling ≈8/step ⇒ ≈1600) is still
  **not** an env-defined lift success. Do not read the lift curve as "solved". This stayed true for all five
  forced-position 1 M runs too (their `evaluations.npz` `ep_lengths` are 200 throughout) even though those
  policies score 19-20/20 on the probe predicates below.
- **Curves to plot**: TensorBoard scalars in `src/runs/<run_id>/TQC_1/` (`rollout/ep_rew_mean` = SB3 rolling
  mean over the last 100 episodes, `eval/mean_reward`, `train/{actor,critic}_loss`, `train/ent_coef`) and
  `src/models/<run_id>/eval_logs/evaluations.npz` (`results` = `[n_evals, 10]` per-episode eval rewards,
  `ep_lengths`). `temp/plot_rewards.py` renders both into `renders/<task>_training_rewards.png`.
- **Outcomes of those runs** (20 deterministic episodes, final weights + saved stats): reach 20/20 successful,
  mean eval reward 238; lift 14/20 by `is_lifted and is_goal` (`:541`, `:544`) but 0/20 by the curriculum
  gate, mean eval reward 1061.

## Forced-position lift collections (measured 2026-12-06)

Five 1 M-step TQC / `delta_end_effector` lift runs with `FORCED_CUBE_POSITION = 0..4`, launched five-wide on
GPU 2 by `temp/pos_sweep.sh`. GPU 2 was shared with a teammate's 19.4 GB Jupyter job, so each run got
**27.2-27.8 steps/s ≈ 10 h wall** (solo would be ~3.2 h at 88 steps/s). Each wrote 20 chunks × 50 000 rows to
the NAS and merged to `$NAS/data/fb/<pos>/lift_merged.npz` (1 000 000 rows, ~767 MB; 3.9 GB for the five).

| position | run id | best eval reward | probe (20 eps, env predicates) | mean probe reward |
| --- | --- | --- | --- | --- |
| center | `ue7f12dy` | 1458.6 | **20/20** | 1370.08 |
| left | `se32hcb7` | 1377.7 | **20/20** | 1374.86 |
| right | `l72xxhqv` | 1362.5 | 19/20 | 1256.53 (one 363.6 outlier) |
| farleft | `8lkbwgz4` | 1377.9 | **20/20** | 1364.07 |
| farright | `bgtiehyp` | 1400.5 | **20/20** | 1396.49 |

`reach` 500 k (`temp/full_runs_v3.sh`): 19/20 successful, mean 237.10, best eval 241.53. Note that
`ep_lengths` stayed at 200 for **all five** lift runs — the env's curriculum gate never advances even for
policies that demonstrably lift (see the bullet above), so keep scoring lift by
`is_lifted and is_goal`, not by the curriculum or `ep_len`. Renders (4 clips per task/position = 28 mp4) and
the seven PNGs are in `renders/` and archived to `$NAS/runs_archive/pos_sweep`.

## FB and FB-CPR training (verified 2026-12-06)

**`src/fb_train.py` trains plain FB** (`metamotivo.fb.FBAgent`), not FB-CPR; FB-CPR is
`temp/fb_cpr_train.py`, which subclasses `Workspace`. `create_agent` (`src/fb_train.py:34`) is misnamed — it
returns an `FBAgentConfig`; the agent must be built as `FBAgent(**dataclasses.asdict(cfg))`
(`FBAgent(cfg)` and `FBAgent(config=cfg)` both fail).

- **Model config is a deliberate copy of metamotivo's reference** (`metamotivo/examples/fb_train_dmc.py:40-95`,
  documented at `src/fb_train.py:41-73`): `norm_obs False`, `f` 1024×1, `actor` 1024×1, `b` 256×2,
  `discount 0.98`, `z_dim 100`, `seq_length 1`, `batch 1024`, `lr_f = lr_b = lr_actor = 1e-4`, `ortho_coef 1`,
  `train_goal_ratio 0.5`. Params: `{'f': 4901064, 'b': 108900, 'actor': 2348039}` = 7 358 003. Do **not** widen
  `f` back to 512×3 or raise `discount` to 0.99: the first run did that and diverged (`fb_offdiag ≈ 5000`,
  `M1 ≈ 120`, `orth_loss ≈ +3500`, best zero-shot avg **117.98 after 2.1 M updates**), while the reference
  config reaches `M1 52.7 ≈ 1/(1-γ) = 50`, `orth_loss` slightly negative, best zero-shot avg **166.58 by
  800 k updates**. The killed run is preserved at `checkpoints/fb_offline_g99_partial2.1M` +
  `logs/fb_offline_g99_partial.log` if you want the comparison.
- **Reward scales**: FB training targets are divided by 8.0 (lift) and 2.5 (reach) — measured dense maxima are
  7.498 and 2.487 per step. **Eval rewards are the env's dense reward unscaled**, so FB eval numbers are
  directly comparable to the TQC probes (~1300 lift, ~238 reach). Zero-shot FB gets 39-190 per task — an order
  of magnitude below the expert; that is the expected gap at this stage.
- **Buffer**: the six merged sets load as `✅ Buffer ready with 5469987 transitions.` (499 500 reach +
  5 × 995 000 lift: seam filtering drops rows whose `terminated` is True — `idx = np.flatnonzero(~term[:-1])`).
- **Throughput / VRAM**: FB runs at 85-115 updates/s solo on GPU 2 and 87/s while FB-CPR co-runs; measured
  per-process VRAM is **6.7 GB for FB** (the 5.47 M-transition buffer on GPU) and **11.1 GB for FB-CPR** (adds
  critic + discriminator + the expert buffer). FB-CPR got 38 updates/s under that co-run contention. Long runs
  are capped with `timeout -k 60 -s INT <secs>` and checkpoints every `--checkpoint-every-steps` make the cut
  lossless (exit code 124 is expected, not a failure).
- **Checkpoints**: `Agent.save` writes `<dir>/{config.json, model/{config.json, model.safetensors},
  optimizers.pth}` — 104 MB per copy for FB, 144 MB for FB-CPR. The rolling `checkpoint/` directory is
  **overwritten on every save** (`src/fb_train.py:400-401`), so you keep only latest + `best checkpoint/`:
  there is **no per-N history** unless you copy the directory yourself. Load with
  `FBAgent.load(work_dir / "best checkpoint")` (`src/fb_train.py:580`); FB-CPR weights need `FBcprAgent.load`.
- **Reading the logs**: the metric dicts printed every `log_every_updates` (default 1000) carry **no step
  field**, so plot x = (line index + 1) × `log_every_updates`; stdout is block-buffered when redirected, so
  metric and eval lines lag the tqdm progress bar by minutes (absence of metric lines is not a stall);
  `q_loss` is always exactly `0.0` (`q_loss_coef` defaults to 0); `orth_loss_diag` is `-z_dim = -100` when the
  backward map is ideal; the `actor_loss` in FB-CPR is `-Q_discriminator.mean() * reg_coeff *
  |Q_fb|.mean() - Q_fb.mean()` (`metamotivo/metamotivo/fb_cpr/agent.py:358`, `scale_reg=True`), which is why
  reaching −60 000 is **not** a blow-up.
- **Resume**: both trainers take `--resume-from <checkpoint dir> --resume-step <N>` (+ `--initial-best-avg-reward`
  in `src/fb_train.py`, `--initial-best-avg` in `temp/fb_cpr_train.py`). `FBAgent.load`
  (`metamotivo/metamotivo/fb/agent.py:315-329`) restores config, weights (`model.safetensors`) and the
  f/b/actor optimizers; it does **not** restore `z_buffer` or, for FB-CPR, the critic/discriminator optimizer
  state. `--resume-step` must equal the update count the checkpoint was written at, or the eval/checkpoint
  cadence and the plot x-axis restart at 0. `num_train_steps` is the **remaining** count: the loop now runs
  `range(resume_step, resume_step + num_train_steps)`. `temp/fb_cpr_train.py` deliberately does **not** route
  resume through `TrainConfig.resume_from` — the parent `Workspace.__init__` would call `FBAgent.load` on an
  FB-CPR checkpoint and `FBAgent(**FBcprAgentConfig-dict)` raises on the critic/discriminator keys.
- **Both FB runs died together at 08:25 UTC on 2026-12-06 when `/` hit 100 %** (not a training fault): the logs
  end in `Traceback … / Error in sys.excepthook: / --- Logging error ---`. They stopped at 1 275 952/3 000 000
  and 486 520/2 000 000 updates with their checkpoints intact. Guardrails since: the watchers
  (`temp/health_watch_fb_v2.sh`, `temp/health_watch_fbcpr.sh`) run every **10 min** (not 20), alarm in two tiers
  (`< 8 G` warn, `< 3 G` hard), and **mirror `logs/fb_offline.log` + `logs/fb_cpr.log` to
  `$NAS/runs_archive/live_logs/` on every snapshot** so the curves never live only on the local disk. The box is
  a shared 1.8 TB volume pinned at 100 %: `uv cache clean` + `~/.cache/pip` freed 19.6 GiB and free space only
  moved to ~4 G, because other tenants (a 32-day vLLM job under `jdk`, alex02256's Jupyter kernel) keep filling it.
- **FB-CPR experts**: rolled from the saved TQC policies in-env (`fb_train=False` + `VecNormalize.load(stats)`,
  `training=False, norm_reward=False`), keeping only episodes that satisfy the probe success predicates, 60 per
  slot, cached at `$NAS/data/expert/expert_<task>[_<pos>].npz` (4.4 MB each). `--expert-in-train-buffer` added
  +65 640 rows (1.2 %). Expert data feeds only `encode_expert` and `update_discriminator` — **FB-CPR never uses
  expert actions** (`metamotivo/metamotivo/fb_cpr/agent.py:134-233`), which is why a state-only rollout buffer
  is enough. Diagnostic to watch: `disc_expert_loss` vs `disc_train_loss` — at 280 k updates they were equal
  (0.006 251 vs 0.006 249), i.e. the discriminator was not separating expert from policy samples, and CPR
  scored 32.6 avg vs plain FB's 50.2 at the same update count; by 400 k updates `Q_discriminator` had climbed
  from ~150 to ~175 and CPR's best avg was 65.55.
- **That diagnostic never resolved, and it is the leading explanation for CPR not beating FB.** At the end of
  the 2.0 M-update run (17:43:48 UTC, rc=0, 1.6 M segment in 9 h 02 min at 49-58 it/s) `disc_expert_loss`
  `0.006 136` and `disc_train_loss` `0.006 136` are **equal to four decimals**, `mean_disc_reward` sits at
  4.398 ±0.002 across the last five log lines and `disc_wgan_gp_loss` is 4.8e-05 — the discriminator gives
  expert and rollout samples essentially the same value, so the CPR term in `actor_loss` is close to a constant
  times `|Q_fb|` and carries no expert signal. Final zero-shot avg at 2.0 M is **214.39** against a **best of
  286.49 written at 12:57 UTC (~1.2-1.3 M updates)**, with only three `New Best` events the whole run
  (84.42 → 162.87 → 286.49): it degraded over its last ~700 k updates. `best checkpoint` and `checkpoint` are
  different weights (md5 `224b81fdba19b05fe6c8934ce335be77` vs `2aff623bc0bcef5e68baf22af3ae2ee2`), and the probe
  matrix above ran against a byte-identical copy of the final best. If CPR is retried, fix the discriminator
  first (`lr_discriminator`, `grad_penalty_discriminator`, the `seq_length`-mean `encode_expert` representation,
  or `expert_asm_ratio` above 0.2) rather than the FB part.
- **`Workspace.__init__` rewrites `<work_dir>/config.json`** (`src/fb_train.py:305`, write at `:339`), so any
  tool that builds a `Workspace` with `--work-dir` aimed at a finished run **destroys that run's config**. On
  2026-12-06 a 2-task smoke probe (`temp/fb_success_probe.py`) clobbered
  `checkpoints/fb_offline_ref/config.json`, and the next probe then silently evaluated only `lift_center` +
  `lift_left` because it read its task list from that file. The probe now hands the `Workspace` a
  `tempfile.mkdtemp()` scratch dir and loads the checkpoint by explicit path. The clobbered file is kept as
  `config.json.clobbered_by_probe` and the real one was rebuilt from the argv echoed in
  `logs/fb_run_v2_p2.log` (`FB_STEPS=1800000`, `resume=…/checkpoint@1200000`, `initial_best=166.58`).
- **Success-rate eval**: `src/fb_train.py:429 Workspace.eval` only reports mean dense reward over
  `num_eval_episodes`, never success. `temp/fb_success_probe.py` reruns the same env/`z`/`agent.act(mean=True)`
  loop but scores every episode with the env predicates copied from `temp/success_probe.py`, and infers `z`
  **once per task** instead of once per episode (the dataset and target slot do not change between episodes, so
  per-episode re-inference only re-draws a different 50k replay subsample — noise plus seconds). Episodes run
  at ~3 s each, so a 6-task × 20-episode pass is minutes. Rendering: `--render` records the first
  `--render-episodes` episodes (default 3) and `--success-only-render` keeps only the clips whose episode
  succeeded (frames are still collected for all of them, since success is only known at the end) — without that
  flag a policy that never succeeds fills `renders/` with failure clips. Measured on `fb_offline_ref/best checkpoint`
  (the 230.07-avg model): **lift_center 0/20, lift_left 5/20**, mean max lift 7.5 mm / 85.7 mm, mean cube→goal
  198.7 mm / 163.3 mm — i.e. dense reward of 153-327 with essentially no lift from the centre slot. The same
  predicates give the TQC lift baseline 18/20, so FB eval reward is **not** a success metric. Full 20-episode
  matrix on `fb_offline_ref/best checkpoint` (avg zero-shot reward 230.07): reach **0/20** (ee→goal 197.3 mm),
  lift_center **0/20** (7.5 mm), lift_left **3/20** (61.0 mm), lift_far_left **3/20** (59.6 mm), lift_far_right
  **0/20** (5.6 mm). The probe is deterministic **within one device and config** at a fixed `--seed` (two
  independent 20-episode `lift_left` passes both gave `3/20`, mean `242.82`), so those are not ±2 sample estimates
  — and repeat passes add nothing, because a 40-episode pass's first 20 episodes are the same episodes.
  **But the z inference subsample is itself a variable**: with only `--num-inference-samples` changed
  (50 000 / 10 000 / 200 000, same GPU and seed), `lift_left` episode 0 scored 714.70 / 772.89 / 472.48 and its
  `max_lift` was 15.1 / 37.0 / 6.1 mm; `--device cpu` vs `cuda` moved the same episode from 765 to 156. Success
  **counts** held up (0/5 in all three), so compare counts across policies and never individual episode
  trajectories — the table is in `temp/fb_prep_plan.md` §K.
  Same matrix on the FB-CPR `best checkpoint` (snapshot at ~1.7 M updates, avg zero-shot reward **286.49**):
  reach **1/20**, lift_center **0/20** (123.16), lift_left **0/20** (521.26), lift_right **0/20** (40.75),
  lift_far_left **0/20** (283.40), lift_far_right **0/20** (754.75) → **1/120 = 0.8 %**; a follow-up 40-episode
  pass put it at **0/40 on all four lift slots that did not crash** (104 lift episodes total, zero lifts). Plain
  FB at 40 episodes: **lift_left 8/40 = 20 %, lift_far_left 8/40 = 20 %** (means 282.19 / 242.37).
  So FB wins on success 6/120 (and 16/80 at 40 eps) vs CPR 1/120 while losing on reward 230.07 vs 286.49.
  Nuance worth knowing before you "fix" the metric: **within** one slot the dense reward does separate the two
  populations — every successful FB lift episode scored **870-927** while its failures sat at 43-280 — but
  **across** slots it does not (CPR's far_right mean 754.83 with 0/40 lifts), and the `best checkpoint` selector
  averages over tasks, so it can still rank the worse policy first.
- **⚠️ REMINDER — open issue, recorded deliberately and NOT being fixed (operator asked for a note only,
  2026-12-06): FB and FB-CPR `best checkpoint` is selected by mean dense eval reward**
  (`src/fb_train.py:498-500`, `if all_tasks_avg_reward > self.best_avg_reward: self.agent.save(...)`), and on
  this task that metric does not track success. Evidence on `fb_offline_ref/best checkpoint`: `lift_far_right`
  mean reward **261.73 with 0/20 lifts and 5.6 mm max lift**, while `lift_left` at a *lower* 242.82 lifts
  3/20; overall **6/120 = 5 %** lift success and 0/20 reach, against the TQC baselines' 18/20 lift and 20/20
  reach under the same predicates. Consequences: (a) never read an FB/FB-CPR eval-reward curve as task
  progress; (b) the saved `best checkpoint` may not be the best *task-performing* checkpoint, and the FINAL
  checkpoint can be worse still (plain FB best 230.07 @1.7 M vs final 140.59 @3.0 M); (c) if FB is ever pushed
  further, checkpoint selection and model comparison must use the success predicates
  (`temp/fb_success_probe.py`), not reward.
- **Rendered probes segfault; unrendered probes are reliable.** `Fatal Python error: Segmentation fault` at
  `mujoco/rendering/classic/renderer.py:205` ← `src/environment.py:301` (`env.render()`), shell exit `rc=139`.
  It is the **EGL renderer itself**, not multi-env state: one-process-per-task still lost `lift_right` on
  2026-12-06 while the other five tasks in the same matrix succeeded, and a second rendered env in one process
  also triggers it. It is flaky (the same 2-task sequence succeeded minutes earlier) and GPU 2 was busy with
  FB-CPR at the time. Mitigations, in order: run without `--render` (reliable, and success rates do not need
  frames), retry the missing task, keep `temp/fb_probe_all.sh`'s one-process-per-task loop, and always pass
  `-X faulthandler` so the crash is identifiable instead of a silent truncation.
- **Render only the episodes you want**: `--render-episode-ids 0,1,9` (added 2026-12-06) records just those
  indices and overrides `--render-episodes`. Do it in a second pass, after a numbers-only pass has identified the
  interesting episode numbers — determinism makes the same index reproduce. Rendering 20-40 episodes per process
  is what got 5 of 12 task-processes killed with `rc=139` on 2026-12-06.
- **FB's real task-success totals** (all logged, no double counting): `fb_offline_ref/best checkpoint` = **16/140
  lift episodes** — `lift_left` 3/20 and 8/40, `lift_far_left` 3/20 and 8/40, zero on center/right/far_right —
  every successful episode scoring 870-927 dense reward. FB-CPR `best checkpoint` = **0/200 lift episodes**
  (`lift_left` mean reward 550.16 with max lift **59.6 mm**, `lift_far_right` mean **754.83** with max lift
  **2.7 mm**) plus 1/40 reach. FB-CPR **final 2.0 M weights** behave better than its reward-selected best:
  `lift_far_right` 1/20, mean **553.83**, max **940.13**, with `ep 0` (860.08, 108.4 mm) and `ep 1` (926.32,
  139.7 mm) `held_high_at_end 1` — it lifts high and fails only the goal-placement predicate. That is the
  concrete cost of the reward-based selector in the ⚠️ bullet above.
- **Exact NAS artifact names** — `$NAS/checkpoints/` holds **`fbcpr_run1`** (not `fbcpr_run`),
  `fb_offline_ref`, `fb_offline_g99_partial2.1M`, each with `best checkpoint/` + `checkpoint/` + `config.json`.
  A probe pointed at `fbcpr_run/checkpoint` exits `rc=1` with `❌ no checkpoint at …`, which is easy to mistake
  for a training or checkpoint bug.
- `metamotivo/` in the tree is a checkout of the installed `metamotivo 0.1.2` (`diff -rq` against site-packages
  is clean), but `import metamotivo` resolves to site-packages and `pyrightconfig.json` excludes the checkout.

## Latent-search rounds (measured 2026-12-06)

`src/latent_search/` compares how a latent is chosen for a task: the production method (`fb_train.Workspace.reward_inference`
over the offline replay buffer) vs an ES search on the z-sphere vs BFM-Track's LSO sequence search, all scored by
`1 - mean_t cos(B(s_t), B(g_t))` against the cached expert rollouts, then evaluated on the *same* 10 seeded episodes.
Read `src/latent_search/README.md` before touching it — it holds the results of rounds 1-2 and the gotchas.

- One round = 4 checkpoints × 6 tasks × 2 searches. Drivers: `temp/latent_v3_snapshot.sh` (freeze the live
  `checkpoint/` + `best checkpoint/` dirs into `logs/latent_search/ckpt_v3/`, copying each twice and hashing, so a
  later round can tell which of the four weights actually moved — `fb_best` was byte-identical across two rounds and
  reproduced its search costs exactly), then `temp/latent_v3b_search.sh` (phases `v3_single` then `v3_seq`, resumable
  per task via `summary.json`, four processes in parallel), `temp/aggregate_latent_search.py`,
  `temp/aggregate_latent_seq.py`, `temp/latent_round_means.py` (round-over-round six-task means),
  `temp/latent_v3_videos.sh` (renders into `renders/latent_by_task/<task>/`).
- Cost: uncontended ~3 min/task single-z, ~2.5 min/task sequence; **on a busy GPU the single-z phase runs ~3x slower
  (400 s per 40-generation search vs 132 s)** and a whole round is ~75 min. The single-z phase loads the 5 469 987
  -transition buffer per process (~7 GB VRAM each), so four processes want ~28 GB on top of the trainers' 18 GB.
- The objective saturates: on the current checkpoints `reward_inference` latents already reach align ≈0.02-0.13, and
  below ≈0.05 the cost no longer ranks returns (measured: align 0.020 → 423.0 reward vs align 0.031 → 65.6 on the same
  task). Do not read a lower cost as a better policy once it is that small.
- **Round 5 (2026-12-07) settled why: the COST function, not the z form.** `temp/latent_r5_search.sh` / `latent_r5b_search.sh`
  / `latent_r5d_search.sh` (the last resumes per task) crossed **both z forms** (single-z ES, per-step LSO) with **three
  costs** — `align`, `reward` (the env's own dense return from 4 resets disjoint from the eval seeds) and `hold` (0.5/0.5
  blend of the env success predicate and a wide soft ramp, `HOLD_STRICT_WEIGHT`) — on 4 checkpoints × 4 tasks
  (`reach lift_center lift_left lift_far_right`) × 3 search seeds = 288 cells, evaluated on 30 paired episodes.
  Mean Δ vs `reward_inference`: **single `reward` +115.5 (13/16 cells up, 0 cells worse than the seed spread)**,
  single `hold` +59.2 with the biggest success gain (**success 0.156 vs 0.033**, predicate up in 14/16), per-step
  `reward` +47.0, per-step `align` +1.0, and **single `align` −25.0 with 7/16 cells significantly WORSE than doing
  nothing**. Switching `align` → `reward` at equal budget is worth **+140.5 in 15/16 cells**; at task-aware cost the
  single z beats the per-step z (−68.5 `reward`, −26.3 `hold`). Four-task means — never mix them with the six-task
  means of rounds 1-4. Tables: `temp/latent_r5_report.py`, `logs/latent_search/r5_cells.csv`.
- Two measurement gotchas that wasted GPU: a `bg_run` driver **was SIGTERMed mid-sweep when the Pi session exited**
  (only 112 of 288 cells survived; the resume-by-`summary.json` driver is what saved it), and `hold_soft` /
  `hold_strict` are per-step `(n, S)` arrays while `align_cost` / `task_cost` / `hold_cost` are `(n,)` scalars —
  `float(sc.hold_soft[0])` raised `TypeError: only length-1 arrays can be converted to Python scalars` **after** every
  search in a phase had finished, losing 70 min. Aggregate over the horizon instead.
- Shell trap that cost a run: `pkill -f '[s]o101_latent_search.py'` still kills the calling shell when the *same
  command line* also mentions the pattern unbracketed (the wrapper's own `pgrep -c -f 'so101_...'`). Bracket every
  occurrence, and kill the driver script before its python children.

## Changes made in this repo (2026-12-04)

Behaviour-preserving fixes, each verified by import/smoke run from the correct CWD:

Behaviour-preserving fixes, each verified by import/smoke run from the correct CWD. Kept as constraints, not a
changelog (per-file diffs are in git history):

- `src/train_rnd.py` / `src/eval_rnd.py`: `sys.path` shims + type-only fixes (see Known breakage — the runtime
  API is still broken).
- `src/2d_robotic_arm/generate_dataset.py:153`: `do_episode_eval(task_name, episode_data_=None)` now builds the
  target before the loop and skips dataset updates when no buffer is passed.
- `src/fb_train.py` + `src/2d_robotic_arm/fb_train_robotic_arm.py`: W&B `group=` uses
  `type(self.agent).__name__`; `eval_tasks` is a `dataclass field(default_factory=…)` (a `__post_init__`
  overwrite silently ignored `--eval-tasks`); a `None` return from `load_data()` raises `ValueError`; unknown
  eval-task names raise instead of leaving `eval_env` unbound; nested `batch["next"]` lookups use one
  `cast(dict, …)`.
- `src/environment.py`: both `_compute_reward` implementations raise `ValueError("Unknown reward_type …")`
  instead of returning `None`; the three constructors annotate `evaluate: bool | str` because `src/train.py`
  passes `"hold"`/`"hoist"`/`"prehoist"`; `last_action_smoothed` is `np.ndarray | None` with a
  `RuntimeError("call reset() before step() …")` guard; `reset()` return types annotated.
- `src/train.py`: signature/annotation fixes only (`evaluate(evaluate_type: bool | str = True, …)` at `:413`,
  `policy_kwargs: dict`, `data_to_save: dict[str, np.ndarray]`, `model.predict(np.asarray(obs), …)`), plus the
  scoped `# pyright: ignore` on the savez call at `:164`.
- Added `.gitignore`, `pyrightconfig.json`, and `typings/mujoco.pyi` (see Static analysis for why the stub is
  load-bearing: without it, ~45 phantom `mujoco.X` errors return).

After that pass a Pyright sweep over `src/` reported **zero type errors** (down from 115 diagnostics).

### 2026-12-06 (agent session: FB / FB-CPR port)

Two things in `src/` changed beyond annotations, both verified:

1. `src/environment.py:491` `SO101LiftEnv._compute_fb_reward` now follows the **active** cube
   (`IDX_CUBE_A_Z_REL = 31` / `49`, selected by `cube_focus_idxs`) instead of assuming cube A, because
   `cube_focus_idxs` is randomised at reset (~50/50 measured in a live chunk) while the goal is the active
   cube's position. Operator chose this over re-collecting with one cube forced.
2. `src/fb_train.py`: `load_data` rebuilt around `load_one(path, reward_scale, cube_pos_idx)` — seam filtering
   (`~terminated[:-1]`), the `action[t+1]`/`reward[t+1]` row convention, per-dataset counts and a missing-set
   warning, `resolve_target_pos_idx` shared with eval, and the reference-matched model config (see "FB and
   FB-CPR training"). `EVAL` loads `work_dir/"best checkpoint"`.

### 2026-12-07 (agent session: audit C1–C6 fixes, smoke only — no retrain/re-score runs)

Implemented `temp/audit_fb.md` (phases 0–1, 3–5 code; phases 2/6 measurement reruns and the Phase-4
FB-CPR retrain were **not** run). Smoke: `temp/smoke_audit_fixes.py` (all PASS) + `--help`/guard checks;
no heavy training, dataset loading, or latent searches were run.

- **C1 (critical):** `temp/fb_cpr_train.py` now defines `CorrectedFBcprAgent(FBcprAgent)` overriding
  `update()` with sampled-mixed-z + relabel mask computed **before** `update_discriminator` (upstream
  order fed `(train_obs, zero-z)` negatives; logs saturated at disc losses ~0.00622). `FBcprWorkspace`
  constructs/loads the subclass; `relabel_ratio != 1` raises in the agent `__init__` and in `main()`
  (the buffer `z` column is a zeros placeholder). **Existing `fbcpr_run1` weights do not test CPR —
  a fresh retrain is still required; do not resume them.**
- **C2:** `Workspace.eval` (`src/fb_train.py`) now logs per-task success v2, legacy z-only success,
  held-high rate, max-lift and min-goal-dist, and saves a separate **`success checkpoint`** selected by
  mean per-task success (reward tie-break; `cfg.selection_metric`, `initial_best_success_*` on resume).
  Legacy reward-based `best checkpoint` is kept during the transition. Dense env reward unchanged.
- **C3:** `temp/fb_success_probe.py` infers z **per episode after reset** by default (`--z-per-episode`
  is a deprecated no-op) with seeded resets; latent-search drivers label fixed-z rows **Track F**
  (reach: not production-comparable) and report the per-episode production baseline as
  `reward_trackP` / Track P in the single-z driver.
- **C4 Phase 1:** `SO101LiftEnv._compute_fb_reward` is goal-height band [0.19, 0.24] m (was point 0.22) ×
  `exp(-||cube_xy − slot_xy||/0.075)` using per-row slot starts (`cube_start_positions` − static model
  base pos (−0.45, 0, 0.4); slot0 buffer xy = (0.20, 0)). Inference sampling in `Workspace` is seeded
  (local generator from `cfg.seed`) and slot-stratified for named lift tasks. Phase 2 (store goals) not done.
- **C5:** lift success v2 everywhere in scope: lifted >0.05 **and** `||cube−goal||_xyz < 0.05` — env
  sparse `is_goal`, `hold_signal` soft+strict (`src/latent_search/so101_latent_search.py`, seq inherits),
  both success probes (legacy z-only column kept for one transition pass), latent eval sites, and the
  FB-CPR expert-success filter. `tdmpc_square/` (out of scope) keeps its own z-only copy.
- **C6:** both latent-search drivers default `--objective reward` (`hold` = success-primary); align/both
  now refuse to start without `--allow-align-objective` (checked before any loading), align stays a
  diagnostic column, and a searched latent is only adopted if it beats its start latent on held-out
  eval seeds (`acceptance_gate` in the report/`adopted` in the npz). Old `temp/latent_r5*.sh` drivers
  pass align explicitly and will now need the opt-in flag or an objective change.
- **Superseded numbers:** old reach fixed-z rows, the old FB-vs-CPR comparison, and reward-selected
  checkpoints must not be quoted (audit reminders). FB weights remain the usable baseline; FB-CPR needs
  the fresh run above before any FB-vs-CPR verdict.

### 2026-12-07 (agent session: second-review R1–R11 code fixes, smoke only — no retrain/rerun launches)

Implemented the R1–R11 code fixes from `temp/audit_fb.md` (the audit's measurement steps — fresh FB-CPR
retrain, affected latent-search reruns, Phase-6 comparison — were **not** run/launched). Smoke:
`temp/smoke_audit_fixes.py` section E (all PASS, A–D still green) + one real 1-generation single-z reward
search (refs=2) and a two-process `roll_out_expert` reproducibility check.

- **R1:** latent-search lockstep costs no longer alias env objects between candidates — `return_cost`/
  `hold_cost`/`return_r`/`hold_r` reuse the same first `n` envs per cost seed, and `rollouts_batch`
  asserts distinct env objects. Align paths unchanged (sequential; assert protects them).
- **R2:** `temp/fb_cpr_train.py` takes `--initial-best-success-rate/-reward`, wires them into
  `TrainConfig`, and warns when resuming without a success-rate seed.
- **R3:** `.gitignore` covers `renders/`, `data/**/*.npz|pkl|pth|data`, and `metamotivo/` (verified with
  `git check-ignore`; those untracked trees no longer appear in `git status`).
- **R4:** `temp/run_rl.py` snapshots `LOG_DIR` before training and scopes post-run intermediate cleanup
  to the one new run dir (deletes nothing unless exactly one appeared), so concurrent sweep runs cannot
  prune each other's rolling checkpoints.
- **R5:** single-z `align_cost` scores post-step frames only with a fixed `steps-1` denominator (early
  termination stays 0). **R6:** single-z costs divide/roll by `effective_steps = min(rollout_steps,
  max_episode_steps)` and seq `S` is capped at the episode horizon (reach `hold/task_cost` can now reach 0).
- **R7:** `roll_out_expert` seeds before reset (SB3 `seed()` applies to the next reset) and `main()`
  seeds globals before the expert loop. **R8:** `TAGeneric` gives TA the right latent dim (was hard-coded
  256); odd-`--n --antithetic` and missing-pycma `--algo cmaes` now fail at parse time.
- **R9:** `TrainConfig.selection_metric` is validated to `"success"` (records the frozen rule, not a switch).
  **R10:** `_compute_fb_reward` treats `cube_focus_idxs=None` (score cube A) and `cube_pos_idxs=None`
  (unknown slot, no position mask) consistently. **R11:** `load_expert_episodes(which=...)` implements
  `"longest"`/`"first"` and rejects anything else.

### Earlier session notes (2026-12-05: SB3 runs on the SO-101 envs)

- Installed `rich==15.0.0` (see Environment setup). `requirements.txt` deliberately left untouched.
- `pyrightconfig.json` gained `{"root": "temp", "extraPaths": ["../src"]}`; it does **not** silence the
  `sys.path` shim in `temp/` scripts, which still carry `# pyright: ignore[reportMissingImports]`.
- New throwaway drivers in `temp/` (probes belong there, not in `src/`): `run_rl.py`, `success_probe.py`,
  `plot_rewards.py`, `full_runs.sh`, then `pos_sweep.sh`, `status_sweep.sh`, the `health_watch*.sh` watchers,
  `full_runs_v2/v3.sh`, `fb_prep_plan.md`, `fb_cpr_train.py`, `fb_queue.sh`. See **Drivers in `temp/`** above
  for what each flag does — the flag-level detail is not repeated here.

## Long-running runs and storage (verified 2026-12-05)

**A `bg_run` background task does not outlive the Pi session.** A 500k reach run launched with
`surviveReload: false` was SIGTERM'd at 441 k steps by a session reload; the task record
(`.pi/tasks/<session>/<id>.json`) is the only evidence:
`"status": "killed", "signal": "SIGTERM", "error": "Killed during Pi session shutdown (new)",
"surviveReload": false, "notified": false` — no terminal notification fired, and the wrapper's trailing
`echo rc=$?` never ran, so the orchestrator log looked silently truncated. For any run longer than a few
minutes: launch with `surviveReload: true` **and** detach the real work with
`setsid bash temp/<driver>.sh &`, having the driver write `logs/<driver>.pid` at start and
`logs/<driver>.done` at exit; let the tracked shell just `while kill -0 $(cat pidfile); do sleep 120; done`.
Then a reload can kill the watcher without killing training (`temp/full_runs_v3.sh` is written that way).

**Crash resilience vs the "final + best only" checkpoint rule** is reconciled in `temp/run_rl.py`:
`--rolling-checkpoint <FREQ>` monkeypatches `train.CheckpointWithStatsCallback` (module-global at
`src/train.py:373`) with `RollingCheckpointWithStats`, which keeps only the newest intermediate
(`prune_intermediate_checkpoints`, ordered by the timestep in the file name, never by mtime), and
`clean_intermediate_checkpoints()` deletes the survivor after `learn()` returns. `keep == 0` is handled
explicitly because `sorted(hits)[:-0]` is empty in Python. `CONFIG["LOG_DIR"]` is CWD-relative (`"./models"`
with CWD `src/` ⇒ `src/models/<run_id>/`), **not** the repo-root `models/` that holds the finals — pruning the
wrong one would sit next to the final `.zip`.

**Resume is not possible from an interrupted SB3 run here**: the final `models/tqc_so101_<task>.zip` and
`models/vec_normalize_<task>.pkl` are written only after `learn()` returns (`src/train.py:395-397`), and
`unzip -l` on an EvalCallback `best_model.zip` shows no `vec_normalize.pkl` inside — so the obs-normalisation
stats are gone and restarting from it would feed a critic trained on the old stats. Budget for a full rerun.

**NAS storage** (`/etc/fstab:15`): `140.109.21.52:/volume1/idlab-shared` → `/mnt/idlab-nas`, NFSv3
`rw,vers=3,rsize=wsize=524288,proto=tcp,hard,timeo=600,sec=sys`, mounted with `defaults,_netdev,nofail`.
21 TiB share / 17 TiB free, no per-user quota visible from the client, RTT 0.29 ms. Sequential
94.5 MB/s write / 106 MB/s read (`O_DIRECT`); a real 50 k-step chunk (42.6 MB compressed) writes in
1.67 s vs 1.33 s local, and reads back in the same time (decompression-bound). Small-file creates are the
weak spot: ~230/s (4.3 ms/op), so keep `src/runs/` (TensorBoard), `src/wandb/` and per-run checkpoints on
local disk and `rsync` them to the NAS afterwards. Project root on the NAS:
`/mnt/idlab-nas/users/charles/robo-arm-fbcpr/{data,checkpoints,runs_archive}`; `temp/run_rl.py --dataset-dir`
points chunk collection straight at it. Two operational traps: `hard` means an NAS outage **blocks** the
writer instead of erroring, and `nofail` means a reboot without the NAS leaves the path present-but-empty,
so `temp/full_runs_v3.sh` refuses to start unless `$NAS/.nas_marker` exists. **`rsync` to this export needs
`mkdir -p` + `-rltD`**: `-a` implies `-og` and chown/chgrp fail with EPERM because of the uid squash (exit 23),
and rsync never creates intermediate directories, so `rsync src/runs/ $NAS/runs_archive/pos_sweep/runs/` dies
with `mkdir … failed: No such file or directory` (exit 11) and, if stderr is silenced, the archive step fails
**silently** — this is how the five-run sweep's `src/{runs,models,wandb}`+`renders` archive produced nothing on
the first pass. Archive with `rsync -rltD` and echo the rc. Permissions are **not** a privacy mechanism here: all nine `users/*` folders and every file inside them are owned by uid **1024** (the server
squashes clients; our local uid is 1005), 8 of them mode 777 setgid, `jdk` the only 775 — `chmod` cannot hide
anything from labmates, so use encryption above the filesystem if confidentiality matters.

## Running several trainings at once (measured 2026-12-05)

An SB3 run here is **CPU-serial, not GPU-bound**: one `run_rl.py` process sits at 96 % CPU (exactly one core),
757 MiB VRAM and **13-16 % of GPU 2** of 97 887 MiB, with 64 cores and load average ~4.6. So five concurrent
runs need ~65 % of one GPU and 5-10 cores; memory (VRAM ~1.2 GB/run, RSS ~2.8 GB/run of 378 GiB free) is never
the limit. Measured cost of co-running: a 3 000-step run alongside a live 1 M run did **64.3 steps/s vs 88-98
alone** (some of that is its two eval passes). The real five-way number is lower and it is **GPU-bound, not
CPU-bound**: with five 1 M lift runs concurrently, GPU 2 sits at **93-94 % util / 3 770 MiB** and each run does
**51-58 steps/s** (load average only 5.9 of 64 cores), so plan on ~5.2 h per 1 M-step run five-wide instead of
the ~3.2 h solo figure.
Set `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` — torch otherwise spawns one thread per core per process.

Three silent-data-loss collisions to handle before launching two runs of the same task:

1. `MODEL_PATH`/`STATS_PATH` are deterministic — `../models/tqc_so101_<task>.zip`, `vec_normalize_<task>.pkl`
   (`src/train.py:56-57`), no seed or run id. `temp/run_rl.py --model-label <sfx>` suffixes RUN_NAME and both
   paths (`src/train.py:evaluate()` and `temp/success_probe.py --model-label` read the same names).
2. Chunk streams: the collector writes `DATASET_DIR/<task>/<task>_chunk_<n>.npz` and `chunk_id` restarts at 0
   (`src/train.py:153`) ⇒ one `--dataset-dir` per run.
3. `temp/plot_rewards.py` auto-picks a run by matching eval episode length to the task (lift 200 / reach 100),
   which is ambiguous when five lift runs share `src/runs/`. Pass `--run-id`, taken from SB3's own verbose line
   in the stage log: `Logging to runs/<id>/TQC_1`.

**Why per-position lift data needs re-collection:** `src/fb_train.py:106-144` loads lift as
`<dataset_root>/{center,left,right,farleft,farright}/lift_merged.npz`, but the `cube_pos_idxs` column of the
chunks from a `FORCED_CUBE_POSITION = -1` run is **-1 for all 50 000 rows** — `src/environment.py:260` emits
`self.forced_cube_pos_idx`, and the randomizing branch (`:627-629`) keeps its draw in a local variable. The data
therefore cannot be split afterwards; `temp/pos_sweep.sh` runs five forced-position 1 M collections
(`--forced-cube-pos 0..4`, `--model-label <pos>`, `--dataset-dir $NAS/data/coll_<pos>`) in parallel and merges
each into `$NAS/data/fb/<pos>/lift_merged.npz`, then plots, probes 20 episodes and renders 4 clips per position.
`temp/success_probe.py` gained `--forced-cube-pos` for exactly this. Its watcher is a **separate file**,
`temp/health_watch_sweep.sh`: a running bash script must never be edited in place (bash reads it by byte
offset), so extend by new file, and `pgrep -c` already prints `0` when nothing matches, so a `|| echo 0`
fallback emits a second line that breaks the arithmetic test.

## Out-of-scope subsystem status (do not invest here)

- `tdmpc_square/` (vendored TD-MPC2, Hydra): `python -m tdmpc_square.train` — the invocation its README
  documents — fails at `tdmpc_square/envs/so101env.py:98` (`ValueError: ParseXML: Error opening file
  '../../simulation/scene.xml'`): that literal assumes the process CWD is exactly two levels below the
  launch dir, while Hydra's default run dir `outputs/<date>/<time>/` is three deep. Workaround if you must
  run it: `hydra.job.chdir=true hydra.run.dir=logs/x/a`. `tdmpc_square/config.yaml:29` `data_dir` and
  `tdmpc_square/config.yaml:60` `model_size` are `???` placeholders; `model_size ∈ {1,5,19,48,317}`
  (`tdmpc_square/common/__init__.py:1`). Left unmodified and excluded from static analysis.
- `metaworld_fb/`: works as its own 3-step pipeline (`metaworld_download.py` →
  `metaworld_preprocess_data.py` → `metaworld_train.py`, default `dataset_root`
  `../../../metaworld_data/parsed_data/fb_metaworld_4tasks_states.pth`), but is excluded from static
  analysis and not used.

## Verified environment state (updated 2026-12-06, `.venv`, CPython 3.12.3)

The pins that matter: `torch 2.9.1+cu128`, `numpy 2.3.5`, `mujoco 4.1.0` (no `py.typed` — hence
`typings/mujoco.pyi`), `mink 1.4.0`, `gymnasium 1.4.0`, `stable-baselines3` / `sb3-contrib 2.9.2`,
`metamotivo 0.1.2`, `wandb 0.31.3`, `tyro 1.0.17`, `tqdm 4.70.1`, `rich 15.0.0`, `matplotlib 3.11.2`.
Also present: `humenv 0.2.0`, `dm-control 1.0.53`, `metaworld 3.0.0`, `tensordict 0.14.3`, `torchrl 0.14.1`,
`datasets 5.2.0`, `pandas 3.1.2`, `scipy 1.18.1`.

This machine has 4× NVIDIA RTX PRO 6000 Blackwell (sm_120) and the **default PyPI wheel is enough**:
`torch==2.9.1` resolves to a `+cu128` build, `get_device_capability()` → `(12, 0)`, CUDA matmul succeeds.
No `--index-url https://download.pytorch.org/whl/cu128` needed. Ignore the install warning
`The package huggingface-hub==2.6.0 does not have an extra named cli`.

Smoke tests that pass from the correct CWD: instantiate `SO101ReachEnv` / `SO101LiftEnv` in **both** control
modes and run 5 `step()`s (obs `(35,)` / `(53,)`, act `(6,)` for `delta_joint_position`, `(7,)` for
`delta_end_effector`, rewards 0.5–1.0); `SO101ReachEnv(fb_train=True, evaluate=True)` → obs `(65,)`;
a bad `reward_type` raises; EGL offscreen render **and** EGL `render_mode="rgb_array"` → `(480, 640, 3)`;
`python fb_train.py --help`; `import train_rnd, eval_rnd` (both resolve `RobotArmEnv` to the 2-D module);
`TrainConfig(eval_tasks=[...])` honours the override; `do_episode_eval('reach_center')` runs a full 2-D
episode under `SDL_VIDEODRIVER=dummy`. Beyond smoke tests: reach 500 k + lift 1 M + five forced-position lift
1 M collections completed end to end (`temp/full_runs_v3.sh`, `temp/pos_sweep.sh`, rc=0), and the FB / FB-CPR
trainers run end to end (buffers load, metrics move, eval executes, checkpoints write) — see "Forced-position
lift collections" and "FB and FB-CPR training".

## Line references

All `path:line` refs above were re-verified on **2026-12-06** against `src/` at HEAD `be6fc70` (with the
uncommitted `src/` changes described in the Changes sections applied). Earlier fix passes shifted
`src/environment.py` by +8…+24 and `src/fb_train.py` by +40…+50 lines, so refs in commit messages, in
`temp/` scratch scripts and in older sections of this file drift. When a ref and a symbol name disagree,
trust the symbol name and re-grep.

`temp/check_agents_refs.py` re-checks refs in this file, but **it misattributes refs across files**: it carries
the last-seen filename into later blocks, so it reported nonsense like `src/train.py:753 (file has 490 lines)`
and `src/2d_robotic_arm/generate_dataset.py:803` for refs that belong to `src/environment.py`. Treat its BAD
lines as leads, and prefer `rg -n` on the symbol.

Note: **this file is untracked** (`git status` → `?? AGENTS.md`, not ignored), which is why its refs drifted
silently. Commit it if you want doc changes to be reviewable. Note that **`src/` itself is modified but
uncommitted** (`git status --porcelain` → `M src/environment.py`, `M src/fb_train.py`, `M src/train.py`,
`M src/train_rnd.py`, `M src/eval_rnd.py`, `M src/2d_robotic_arm/*`, `M .gitignore`), so the 2026-12-05/06
changes above have **no committed diff yet** — only the 2026-12-04 fixes are in history once committed.

## Agent working rules

- **Verify with cheap smoke tests**, not long training runs: import the module from the correct CWD, then a
  few env `reset()`/`step()` calls, then a training script clamped to a few steps. Real runs are not cheap:
  87–98 steps/s means 500k steps ≈ 85–95 min per task and the 1.5 M default ≈ 4.2–4.8 h per task.
- Run probes with `.venv/bin/python`, `WANDB_MODE=disabled`, and (for 2-D code) `SDL_VIDEODRIVER=dummy`.
- Never launch a run longer than a few minutes without `surviveReload: true` plus a `setsid`-detached driver
  that writes a pidfile and a `.done` marker — a Pi session reload SIGTERMs ordinary `bg_run` tasks (see
  "Long-running runs and storage").
- Put generated datasets on the NAS (`/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data`) and verify the mount
  before starting a queue; keep hot small-file streams (`src/runs/`, `src/wandb/`) local and `rsync` after —
  with `mkdir -p` + `-rltD`, never `-a`.
- For FB/FB-CPR progress use `temp/plot_fb.py` on the text logs; do not infer stall from a missing metric line
  (stdout block-buffering) and do not assume the rolling `checkpoint/` directory holds history — it is
  overwritten in place.
- Score lift success with the env predicates (`temp/success_probe.py`), never with `ep_len == 200` or the
  curriculum gate, which never advances.
- Never point a dry run, stub or `PY=<echo-script>` argv test at a production log path: `> logs/fb_offline.log`
  truncates it. Verify argv against a throwaway path (this destroyed the two 2026-12-06 FB run logs; only the
  archived wandb runs and the rendered PNGs survived).
- Delete generated `models/`, `src/models/`, `logs/`, `outputs/`, `runs/`, `wandb/`, `__pycache__/` and any
  `src/*.mp4` left by `evaluate()` after probing, and keep them out of commits.
- Do not silently "fix" documented breakage — re-verify it first, and record what you changed above.
- `temp/` is the author's scratch area; put new one-off probes there too rather than in `src/`.
- No formatter is configured. Match the surrounding file's style and keep each file's config style.
