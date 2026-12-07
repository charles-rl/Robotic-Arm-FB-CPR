# FB-CPR config prep — `src/fb_train.py` (plan only, no code changed yet)

Decisions taken with the user on 2026-12-05:
- Re-collect lift 5x, one run per forced cube position. **Amended while running: 1M steps each** (the queue
  that is live now is five 1M runs), not the 200k originally planned.
- ~~Force Cube A in those collections (`forced_cube_focus_idx=0`) via a `temp/` wrapper.~~ **Superseded**
  (user decision, 2026-12-05): the five collections measure `cube_focus_idxs = {0: 25600, 1: 24400}` — cube
  focus is random, and re-collecting would cost another ~7 h of GPU 2. Instead **FB now follows the active
  cube** (see "Implemented 2026-12-05" below), which keeps every transition and is arguably more correct.
  `--force-cube-a` is therefore **not** needed.
- FB: **4M gradient steps**, eval **every 100k**, **all 6 eval tasks**.
- Raise `lr_b` and `lr_actor` from `1e-6` to `1e-4` in `create_agent`.
- wandb stays **offline** (no API key on this box).

## 1. Measured facts about the data actually being written (reach chunk 0, 50k steps)

```
observation      (50000, 65) float64     action  (50000, 7) float32
physics          (50000, 38) float64     reward  (50000,)   float32
terminated       (50000,) bool           raw_motor_ctrl (50000, 6) float64
task_ids / episode_ids / cube_focus_idxs / cube_pos_idxs : (50000,) int64
```

- `observation` is the 65-dim `fb_obs` **because `fb_train` defaults to False** (`src/environment.py:408`,
  `:740`) and `info["fb_obs"]` is written only in that else-branch (`:479` lift, `:792` reach).
  With `fb_train=True` the key is absent and `DataCollectorCallback` writes **zero chunks**
  (`src/train.py:160` early-return on an empty observation buffer).
- reach `reward/step`: min 0.079, p50 0.605, p99 1.282, **max 2.493**, mean 0.596
  -> `reach_reward_scale = 1/2.5` (`src/fb_train.py:96`) is **well calibrated** (post-scale max 0.997).
  Keep it. `lift_reward_scale = 1/8.0` must be re-measured against a real lift chunk before the run.
- `terminated` fires at steps 99, 199, 299, ... i.e. it is SB3's `dones` **including TimeLimit
  truncation**, so episode ends *are* marked in the buffer. Only the `[1:]`/`[:-1]` shift across
  chunk/merge boundaries creates fake transitions (1 per boundary: 24 total for 10 reach + 20 lift chunks).
- Metadata reality (this is the part AGENTS.md gets wrong):
  - `task_ids`: reach 0 (`:744`), lift 1 (`:420`) — real.
  - `cube_pos_idxs`: records `self.forced_cube_pos_idx` (`:260`) → **-1** for the mixed run, `k` for the
    re-collections. The actual sampled position in `reset()` (`:627-629`) is a local and is never stored.
  - `cube_focus_idxs`: real 0/1 for **lift** only (`:636-640`); **-1 for reach** (reach never sets it).
  - `episode_ids`: **not an episode counter.** It is the lift **curriculum stage** (0 hold / 1 hoist /
    2 prehoist / 3 default, `:658-691`), and **-1 for reach**.
  - None of `task_ids`/`episode_ids` are used in the body of `_compute_fb_reward` (`:491-532` uses only
    `obs`, `cube_focus_idxs`, `cube_pos_idxs`), so the dead metadata costs nothing today.
- With Cube A forced, `focus_mask = (cube_focus_idxs == 0)` (`:518`) passes for **every** lift step;
  with the default random focus, ~half the lift data would get inference reward 0.

## 2. Target dataset layout (what `load_data` reads, `src/fb_train.py:106-108` and `:141`)

```
data/fb/center/lift_merged.npz    data/fb/left/lift_merged.npz    data/fb/right/lift_merged.npz
data/fb/farleft/lift_merged.npz   data/fb/farright/lift_merged.npz
data/fb/reach_merged.npz
```
=> `--dataset-root ../data/fb`. Anything missing only prints `⚠️ SKIPPING missing path`, so the five
lift dirs must exist or lift silently contributes nothing.

The already-running mixed `data/lift/` (1M steps, `FORCED_CUBE_POSITION=-1`) is **not loadable** into this
layout — its `cube_pos_idxs` are all -1 and its steps mix all five slots. Keep it as the SB3 baseline's
byproduct until FB runs, then prune.

## 3. Collection queue (runs after reach 500k + lift 1M finish, GPU 2)

For `pos` in center=0, left=1, right=2, farleft=3, farright=4 — each in its own `DATASET_DIR`, because
`chunk_id` restarts at 0 in every process (`src/train.py:153`) and would silently overwrite:

```bash
cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline ../.venv/bin/python \
    ../temp/run_rl.py --task lift --forced-cube-pos <k> --timesteps 200000 \
    --eval-freq 200000 --no-per-step-checkpoints        # 1 eval per collection: curves not needed here
```

Needed in `temp/run_rl.py` (temp only, no `src/` change): a `--dataset-dir` override
(`save_dir` is `os.path.join(CONFIG["DATASET_DIR"], CONFIG["TASK"])`, `src/train.py:378`) and a
`--force-cube-a` flag that wraps the env class, e.g.
`functools.partial(SO101LiftEnv, forced_cube_focus_idx=0)` re-exported as `train.SO101LiftEnv`.

Merge into the per-position dirs (`merge_chunks.py` names the output `{task}_merged.npz`):

```bash
cd src && ../.venv/bin/python merge_chunks.py --task lift  --input_dir ../data/coll_<pos>/lift --output_dir ../data/fb/<pos>
cd src && ../.venv/bin/python merge_chunks.py --task reach --input_dir ../data/reach           --output_dir ../data/fb
```

Cost: 5 x ~36 min (200k at the measured ~93 steps/s, one eval each) ≈ **3.1 h GPU**, 5 x 4 = 20 chunks
≈ **1.2 GB**, merged copies ≈ 1.0 GB.

Expected buffer after merge: ~1.5M transitions. On-GPU `DictBuffer` ≈ (65+65+7+38+38) x 4 B ≈ 1.5 GB
(`physics` is stored in the buffer but never read by `agent.update` — dropping it would halve that).

## 4. FB run command (the config we want)

```bash
cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline ../.venv/bin/python fb_train.py \
    --dataset-root ../data/fb \
    --work-dir ../models/fb \
    --num-train-steps 4_000_000 \
    --eval-every-steps 100_000 --num-eval-episodes 3 --num-inference-samples 10_000 \
    --eval-task reach --eval-task lift_center --eval-task lift_left --eval-task lift_right \
    --eval-task lift_far_left --eval-task lift_far_right \
    --checkpoint-every-steps 250_000 \
    --device cuda
```

Against the repo defaults (`src/fb_train.py:193-208`):

| Key | Default | Proposed | Why |
| --- | --- | --- | --- |
| `dataset_root` | `"../../../fb_data"` | `../data/fb` | default is not valid from `src/` |
| `work_dir` | `"../models"` | `../models/fb` | default puts `models/checkpoint` + `models/best checkpoint` on top of the SB3 zips |
| `num_train_steps` | 4_000_000 | keep 4M | user choice |
| `eval_every_steps` | 10_000 | 100_000 | 401 evals -> 41; eval was ~2.2M MuJoCo steps vs the updates themselves |
| `num_eval_episodes` | 5 | 3 | 6 tasks x 200-step lift eps |
| `num_inference_samples` | 50_000 | 10_000 | one call per episode (was 12k calls x 50k) |
| `eval_tasks` | 6 tasks | keep 6 | user choice |
| `checkpoint_every_steps` | 100_000 | 250_000 | 40 saves -> 16 on a 99%-full disk (measure `FBAgent.save` size first) |
| `use_wandb` | True | True + `WANDB_MODE=offline` | no API key; `wandb_ename` `charlessosmena0-academia-sinica` is not ours |
| `log_every_updates` | 1000 | keep | |
| `load_n_episodes`, `log_dir`, `domain_name`, `task_name`, `dataset_expl_agent` | — | unused | grep: 0 reads anywhere |

`create_agent` (`src/fb_train.py:44-70`) proposed changes, pending the code pass:
`lr_b` `1e-6 -> 1e-4` and `lr_actor` `1e-6 -> 1e-4` (FB reference uses 1e-4 for all three; at 1e-6 the
backward map and goal-conditioned actor barely move in 4M steps). Unchanged: `seq_length 1`, `z_dim 100`,
`batch_size 1024`, `discount 0.99`, `fb_pessimism_penalty 0.0`, `actor_pessimism_penalty 0.5`,
hidden 512 / layers f3 actor2 b2, `norm_obs True`, `norm_z True`, `ortho_coef 1.0`, `train_goal_ratio 0.5`.

## 5. Bugs that blocked FB correctness — **all fixed in the 2026-12-05 code pass**

1. **`lift_far_left` / `lift_far_right` were placed wrong**: `Workspace.eval` tested `"left"`/`"right"` before
   `"farleft"`/`"farright"`, so those tasks got `forced_cube_pos_idx` 1/2 while `reward_inference`'s `pos_map`
   asked for 3/4. **Fix:** one module-level `CUBE_POSITIONS` / `CUBE_POSITION_IDX` and a single
   `resolve_target_pos_idx(task_parts)` used by *both* call sites; unknown names now raise instead of
   silently becoming -1.
2. **EVAL mode could not load its own checkpoint**: saved to `work_dir/"best checkpoint"` but loaded
   `work_dir/"server/best checkpoint"`. **Fix:** load the path that is written.
3. **Silent partial loading**: `load_data` now prints a per-dataset transition count and warns loudly when
   fewer than 5 lift position sets (or reach) are present, and returns `None` -> `ValueError` when nothing
   loaded at all.
4. **`lift_reward_scale = 1/8.0` is now verified**: measured on `data/coll_left/lift/lift_chunk_0.npz`
   (2026-12-05, 50 000 steps): reward/step min -0.038, p50 3.987, p99 5.179, **max 7.498**, mean 2.744 ->
   post-scale max 0.94. Keep 1/8.0 (reach stays 1/2.5, post-scale max 0.997).
5. **Curriculum-stage mix of the new collections is now measured** (same chunk):
   `episode_ids = {0: 11000, 1: 10200, 2: 17400, 3: 11400}` — all four stages present, stage 3 (default)
   only 23%. `_compute_fb_reward` targets a fixed relative height 0.22 m regardless of stage, which stays
   workable, but FB sees stage-0 data where the cube is *placed in the air*.

## Storage: NAS offload (decided 2026-12-05)

NAS = `140.109.21.52:/volume1/idlab-shared` -> `/mnt/idlab-nas` (NFSv3, `rw,vers=3,rsize=wsize=524288,proto=tcp,hard,timeo=600,sec=sys`, `_netdev,nofail` in `/etc/fstab:15`). 21 TiB share / **17 TiB free**; no per-user quota visible from the client. RTT 0.29 ms (on-prem). Sequential 94.5 MB/s write / 106 MB/s read (`O_DIRECT`). Small-file creates ~230/s (4.3 ms/op) -> keep the continuous small-file streams (TensorBoard events, `src/wandb/`, SB3 per-step checkpoints) on local disk and `rsync` them after each run.

Real-workload probe: a 50k-step chunk with the collector's exact keys compresses to 42.6 MB and takes **1.67 s on the NAS vs 1.33 s local** (+0.34 s per chunk, i.e. once per 50k steps ~= every 9 min; ~7 s across the whole 5x200k collection). Read-back is decompression-bound, not I/O-bound (0.22 s NAS vs 0.24 s local).

Permissions: **left as-is.** All 9 personal folders are 777 setgid except `jdk` (775). The server squashes every client to **uid 1024**, so `chmod` cannot create privacy (our local uid is 1005). Do not chmod.

Layout (created):
```
/mnt/idlab-nas/users/charles/robo-arm-fbcpr/
  data/                       # merged npz live here; fb/{center,left,right,farleft,farright}/lift_merged.npz
  data/coll_<pos>/lift/       # per-position collection chunks (DATASET_DIR override)
  checkpoints/                # FB --work-dir  (fb_models/checkpoint, fb_models/best checkpoint)
  runs_archive/               # rsync target for src/runs, src/models, src/wandb after each run
```

Commands therefore become (`NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr`):
```bash
cd src
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline ../.venv/bin/python ../temp/run_rl.py \
  --task lift --forced-cube-pos <k> --timesteps 200000 --eval-freq 200000 \
  --no-per-step-checkpoints --dataset-dir $NAS/data/coll_<pos> --force-cube-a
../.venv/bin/python merge_chunks.py --task lift --input_dir $NAS/data/coll_<pos>/lift --output_dir $NAS/data/fb/<pos>
../.venv/bin/python merge_chunks.py --task reach --input_dir ../data/reach --output_dir $NAS/data/fb
../.venv/bin/python fb_train.py --dataset-root $NAS/data/fb --work-dir $NAS/checkpoints/fb \
  --num-train-steps 4000000 --eval-every-steps 100000 --num-eval-episodes 3 \
  --num-inference-samples 10000 --device cuda
```
Still to add in `temp/run_rl.py`: ~~`--dataset-dir` (DATASET_DIR override) and `--force-cube-a`~~ —
`--dataset-dir`, `--model-label` and `--forced-cube-pos` exist and are in use by the live sweep;
`--force-cube-a` was dropped when the user chose follow-the-active-cube instead of re-collecting.
Verify the NAS is mounted (`df /mnt/idlab-nas`) before starting the collection queue: with `nofail` a
missing mount makes these paths fail loudly, and with `hard` an outage mid-run blocks the writer instead of erroring.

## FB transfer prep — advisor items, verified against the metamotivo API (2026-12-05)

`metamotivo/` in the repo is an upstream git checkout (`metamotivo/metamotivo/**`, `examples/fbcpr_train_humenv.py`,
`examples/fb_train_dmc.py`, `tutorial.ipynb`). `diff -rq metamotivo/metamotivo .venv/lib/python3.12/site-packages/metamotivo`
is clean, so the checked-in source and the installed 0.1.2 are identical — but `import metamotivo` resolves to
**site-packages** (repo root is not on `sys.path`, and `pyrightconfig.json` excludes `metamotivo/`). Line refs below are
into the repo copy; they match the running code.

### A. The four "do this before any run" items, checked against this repo

1. **Strip episode-boundary seams — right idea, wrong column.** The advisor's filter `episode_ids[:-1] != episode_ids[1:]`
   is **wrong for this repo**: `episode_ids` is not an episode counter — it carries the lift *curriculum stage*
   (0 hold / 1 hoist / 2 prehoist / 3 default, `-1` for reach; written in `src/environment.py:658-691`). Filtering on it
   would delete valid mid-episode transitions and keep the real seams. Use the done flag instead, which is exactly what
   upstream does at collection time (`examples/fbcpr_train_humenv.py:296` `indexes = ~done`):
   - measured in `data/reach/reach_chunk_0.npz`: `terminated` is True at indices 99,199,299,… (500 per 50 000 steps,
     i.e. every `max_episode_steps = 100` TimeLimit); lift marks every 200. There is **no `truncated` key**.
   - in `src/fb_train.py:load_data()` (which currently pairs `observation[:-1]` with `observation[1:]`): build pairs
     **per chunk** and drop each chunk's last row (`keep[-1] = False`) — chunk joins are false transitions because
     `load_data` concatenates 10 (reach) / 20 (lift) chunks — then additionally drop rows where `terminated[:-1]`.
   - only if we later need per-episode slicing from stored rollouts must the collector write a real episode counter
     (`src/train.py:152-164`, `_save_chunk`); until then chunk + `terminated` is sufficient and provable.
2. **Chunk-dir hygiene** — done. `chunk_id` restarts at 0 per process (`src/train.py:153`), so collection now uses a
   distinct `--dataset-dir` per run, and the killed run's chunks were moved to
   `…/robo-arm-fbcpr/data/reach_partial_441k/`.
3. **Verify paths/flags at launch** — already staged above: `--dataset-root $NAS/data/fb`, `WANDB_MODE=offline|disabled`,
   grep the log for `⚠️ SKIPPING missing path` (`src/fb_train.py:109,144`), and the position directory names must match
   `cube_pos_idxs` 0..4 or `pos_mask` (`:524`) zeroes every lift reward. `init_replay_buffer` now raises if nothing loaded.
4. **Predicate-based success tracking, not dense curves** — already the plan (`temp/success_probe.py` 20 eps + the
   24-clip position × episode matrix). On eval volume: `num_eval_episodes` default 5 (`src/fb_train.py:226`); we chose 3
   × 6 tasks. Upstream also evaluates every eval step, so raising to 5 costs ~1.7× eval time — revisit if eval curves
   look noisy (reach eval std was ±16-65 across 10 episodes).

### B. What an FB-CPR port actually requires (read from `metamotivo/metamotivo/fb_cpr/{agent,model}.py`)

- `FBcprAgent` subclasses `FBAgent`; `FBcprAgent.TrainConfig` (`fb_cpr/agent.py:21-33`) adds `lr_discriminator=1e-4`,
  `lr_critic=1e-4`, `critic_target_tau=0.005`, `critic_pessimism_penalty=0.5`, `reg_coeff=1`, `scale_reg=True`,
  **`expert_asm_ratio=0.0`**, `relabel_ratio=1`, `grad_penalty_discriminator=10.0`, `weight_decay_discriminator=0.0`.
  FB base defaults (`fb/agent.py:21-38`): `lr_f/lr_b/lr_actor=1e-4`, `train_goal_ratio=0.5`, `fb_target_tau=0.01`,
  `ortho_coef=1.0`, `actor_pessimism_penalty=0.5`, `stddev_clip=0.3`, `batch_size=1024`, `discount=None`,
  `use_mix_rollout=False`, `update_z_every_step=150`, `z_buffer_size=10000`.
- Model side (`fb_cpr/model.py:17-41`): `archi.critic = CriticArchiConfig(hidden_dim=1024, hidden_layers=1,
  embedding_layers=2, num_parallel=2, ensemble_mode="batch")` and `archi.discriminator =
  DiscriminatorArchiConfig(hidden_dim=1024, hidden_layers=2)` on top of `FBModel.Config`. Switching the agent class in
  `src/fb_train.py:262` means constructing an `FBcprModelConfig`, and `Config` nests `model` / `train` — `config_from_dict`
  keys must line up.
- **The 60/20/20 z mixture is a config pair, not new code**: `sample_mixed_z` (`fb_cpr/agent.py:100-120`) multinomials over
  `[train_goal_ratio, expert_asm_ratio, 1 - p_goal - p_asm]`. The paper's mixture ⇒ `train_goal_ratio=0.6`,
  `expert_asm_ratio=0.2`. With shipped defaults (`train_goal_ratio=0.5`, `expert_asm_ratio=0.0`) **no z is ever
  expert-encoded**, and `src/fb_train.py:63` leaves 0.5.
- **`seq_length` degeneracy is mechanistic, not stylistic**: `encode_expert` (`fb_cpr/agent.py:122-133`) reshapes
  `B(next_obs)` to `(batch//seq_length, seq_length, d)` and **means over the sequence** → at `seq_length=1` every expert z
  is one state's `B(s')` and the discriminator (`update_discriminator`, `:245-274`, WGAN-GP with
  `grad_penalty_discriminator=10`) matches single states instead of a grasp-and-lift trajectory. Upstream FB-CPR uses
  `seq_length=8` (`examples/fbcpr_train_humenv.py:433`) and `use_mix_rollout=1` (`:430`); `src/fb_train.py:46` has 1.
  Pick **8**: `FBcprAgent.__init__` (`fb_cpr/agent.py:48-51`) silently rounds `train.batch_size` up to a multiple of
  `seq_length`, and `1024 % 8 == 0` keeps it exactly 1024 (a value like 5 would make it 1025).
- **`update()` contract** (`fb_cpr/agent.py:135-146`): needs `replay_buffer["train"]` samples carrying
  `observation`, `action`, `next.observation`, `next.terminated` **and `z`**, plus
  `replay_buffer["expert_slicer"].sample(batch_size)` returning `observation` + `next.observation`.
  Our npz has no per-transition `z`. Upstream stores the rollout's z at collection time
  (`examples/fbcpr_train_humenv.py:283` `"z": context[indexes]`, plus `"step_count"`). Offline options: (a) attach z by
  encoding each transition's `next_obs` through B once at load, or (b) keep `relabel_ratio=1`, which replaces ~every
  train z with a fresh mixed z (`:162-164`) — the key must still exist, just its values are ignored.
- **`TrajectoryBuffer`** (`metamotivo/metamotivo/buffers/buffers.py:111-186`): `capacity, device, seq_length,
  output_key_t=["observation"], output_key_tp1=["observation"]`; `extend(data: List[dict])` stores **one dict per
  episode**, so "slices never cross a reset" is guaranteed by *how we split the npz* (the `terminated` boundaries from
  A.1), not by any flag inside the buffer. `sample()` raises `ValueError` unless `batch_size >= seq_length` and
  `batch_size % seq_length == 0`, and picks `time_idx = torch.randint(0, length - seq_length - 1)` → an episode shorter
  than `seq_length + 2` raises `IndexError`, so success-filtering must also drop short episodes.
  Restrict `output_key_t/tp1` to `observation`: the buffer keeps everything on its `device`, and our float64 obs (65) +
  physics (38) would park ~0.8 GB per 1 M transitions in VRAM for keys the agent never reads.
  `update_priorities(priorities, idxs)` exists → the soft alternative to hard success filtering.
- **Online rollout loop already has its parts on `FBAgent`**: `use_mix_rollout`, `update_z_every_step=150`,
  `maybe_update_rollout_context(z, step_count)` (`fb/agent.py:301`), `z_buffer` (`z_buffer_size=10000`),
  `act(obs, z, mean=True)` (`:115`). The reference driver is
  `examples/fbcpr_train_humenv.py:185-325`: build `replay_buffer = {"train": DictBuffer(capacity=buffer_size, device=…),
  "expert_slicer": TrajectoryBuffer(seq_length=model.seq_length, …)}` (`:206-208`), seed with random actions below
  `num_seed_steps`, then `context = agent.maybe_update_rollout_context(z=context, step_count=step_count)` →
  `agent.act(obs, z=context, mean=False)` (`:290-296`), `train.extend(data)` (`:302`), and
  `for _ in range(num_agent_updates): agent.update(replay_buffer, t)` every `update_agent_every` steps (`:304-306`).
  Note it drops seams with `indexes = ~done` (`:296`) — the upstream answer to A.1.
- **Prioritising the expert set instead of deleting it** is the upstream pattern: priorities come from eval metrics, are
  clamped to `[prioritization_min_val, prioritization_max_val]`, then rank-inverse-weighted
  (`priorities[mask] = 1/n` per bin) and pushed with `update_priorities`
  (`examples/fbcpr_train_humenv.py:222-250`). Our analogue: per-episode priority from the env predicates
  (`is_lifted and is_goal`) rather than the curriculum gate — the last 500 k lift run scored 14/20 by the predicates but
  **0/20** by `is_success`, so gating on the curriculum flag would empty the expert set.
  The npz does not store predicate outcomes: score them either by re-simulating episodes or from obs columns
  (lift `IDX_CUBE_A_Z_REL = 31` vs target 0.22 m; reach EE at `obs[:,12:15]` vs goal).

### C. Staging (still no `src/` edits until this is approved)

1. **Offline FB** (agreed already): `FBAgent`, 4 M steps, eval every 100 k, `lr_b`/`lr_actor` 1e-4, `seq_length=1`,
   buffers = `{"train": DictBuffer}` only, seams fixed per A.1.
2. **Offline FB-CPR warm-start**: same transitions + `expert_slicer` from predicate-filtered episodes,
   `seq_length=8`, `train_goal_ratio=0.6`, `expert_asm_ratio=0.2`, z attached via `B(next_obs)` at load (or rely on
   `relabel_ratio=1`).
3. **Online FB-CPR**: new `temp/` driver mirroring `examples/fbcpr_train_humenv.py` against `SO101FBEnv`/`SO101LiftEnv`
   before anything in `src/` changes — `src/fb_train.py` stays the offline path.

## Implemented 2026-12-05 — stage 1 (offline FB) code pass

Done while the five 1M collections were still running; GPU 2 untouched.

`src/environment.py` — `SO101LiftEnv._compute_fb_reward` now **follows the active cube** instead of discarding
Cube B steps. Facts that make this correct: the 65-dim `fb_obs` always carries **both** cubes
(`_update_fb_buffer` at `:169-172` writes `fb_obs[29:47]` = cube A, `fb_obs[47:65]` = cube B) and each 18-dim
cube block starts with position relative to `base_pos_world` (`_get_cube_data` at `:123-130`), so
`IDX_CUBE_A_Z_REL = 31` and the new `IDX_CUBE_B_Z_REL = 49`. The old code did
`focus_mask = (cube_focus_idxs == 0)` and multiplied the height reward by it, i.e. **~49% of every lift
dataset scored 0**. Now: `active_z = torch.where(focus == 1, obs[:, 49], obs[:, 31])` (anything not 1 —
including the -1 reach writes — falls back to cube A, which is always populated), `height_reward =
exp(-10*|active_z - 0.22|)`, and only `pos_mask` remains multiplicative. `cube_focus_idxs` and `obs` are both
stored at t+1 by `load_data`, so they refer to the same step. The 53-dim `evaluate` obs layout (focused cube
only at 29-47) is a different layout and never reaches this function.

`src/fb_train.py`:
- `load_data` rewritten around a single `load_one(path, reward_scale, cube_pos_idx)` (the old lift/reach blocks
  were near-duplicates). It drops **seams** with `idx = np.flatnonzero(~terminated[:-1])` and then indexes
  `[idx]` for the t side and `[idx+1]` for the t+1 side — upstream's `indexes = ~done` pattern. Because
  `merge_chunks.py` concatenates chunk_0..chunk_n, chunk joins live *inside* the merged array and are
  otherwise invisible; with `terminated` firing every `max_episode_steps` (reach 100, lift 200) and 50 000
  divisible by both, the same mask removes chunk seams too. `next.terminated` is therefore all-False by
  construction (no fake terminals in the buffer). `episode_ids` is never used for this — it is the curriculum
  stage.
- Single `CUBE_POSITIONS` / `CUBE_POSITION_IDX` + `resolve_target_pos_idx(task_parts)` shared by the eval env's
  `forced_cube_pos_idx` and `reward_inference`'s `target_pos_idx`; unknown lift positions raise. Fixes the old
  `farleft` -> 1 mismatch.
- Per-dataset transition counts printed, plus an explicit warning when fewer than 5 lift position sets load.
- `create_agent`: `lr_b` and `lr_actor` `1e-6 -> 1e-4`.
- EVAL mode loads `work_dir/"best checkpoint"` (it asked for a non-existent `server/` subdirectory).
- Data on NAS now: `data/fb/reach_merged.npz` (315 MB, 500 000 steps, merged from the 10 reach chunks).

**CPU smoke test passed** (2026-12-05, 1200 updates, `--device cpu`, 4 threads, reach data only, work-dir
`/tmp/fb_smoke` since deleted):
- seam filtering exact: `-> reach: 495000 transitions after seam filtering` = 500 000 − 500, and 500 is exactly
  the number of `terminated` flags in reach data (`max_episode_steps = 100`).
- the new missing-data warning fired correctly: `⚠️ 5 of 5 lift position sets are missing — ...`.
- learning is happening: `fb_diag` −11.96 → −37.3 → −65.9 → −87.1 → −102.3, `fb_offdiag` 18.1 → 76.9,
  `orth_loss_diag` pinned at −100 (= −1 × d_z with d_z = 10, as designed), `actor_loss` −2.44 → −7.10,
  `q` rising in lockstep, `M1` 6.29 → 11.76, `z_norm`/`B_norm` steady at 10.0.
- eval path works for both task types (`reach` and `lift_center` scored, `🌟 New Best Model! Avg Reward: 39.18`)
  and `work_dir` filled up: `best checkpoint/`, `checkpoint/`, `config.json`.
- throughput: **5.9 updates/s on 4 CPU threads** (1200 updates in 204 s). That says nothing about GPU speed but
  it means the 4M-step decision is worth re-checking against a measured GPU rate before committing overnight.

**tyro flag correction** (verified with `fb_train.py --help`): the boolean is `--no-use-wandb`
(`--use-wandb False` exits 2 with `Unrecognized options: False`) and eval tasks take one list:
`--eval-tasks reach lift_center` (repeated `--eval-task` is unrecognized). AGENTS.md now says this.

---

## E. Stage 2 implemented: `temp/fb_cpr_train.py` (2026-12-05, offline FB-CPR)

Written while the five 1 M lift collections were still training. It subclasses the existing `Workspace` in
`src/fb_train.py` rather than duplicating it, and sources `expert_slicer` from the **TQC policies themselves**
(what the user asked in m00795), not from the recorded dataset.

Run it (GPU 2, after the sweep finishes):

```bash
cd src
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline ../.venv/bin/python ../temp/fb_cpr_train.py \
  --dataset-root /mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/fb \
  --work-dir /mnt/idlab-nas/users/charles/robo-arm-fbcpr/checkpoints/fb_cpr \
  --expert-dir /mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/expert \
  --num-train-steps 4000000 --eval-every-steps 100000 --num-eval-episodes 5
```

Design notes worth keeping:

- **Why the saved policies work as experts**: `TQC.load('../models/tqc_so101_lift.zip')` reports
  `observation_space (53,)`, so those policies were trained with `fb_train=False` (AGENTS.md's
  "`train.py` builds every env with `fb_train=True`" applies to the *dataset collector*, not the training env).
  `SO101LiftEnv(fb_train=False)` / `SO101ReachEnv(fb_train=False)` return `info["fb_obs"]` with the full 65-dim
  FB observation (`src/environment.py:472-480` and `:791-799`), so an expert episode is recorded in exactly the
  space FB-CPR trains on. No dim surgery anywhere.
- **Expert episodes are success-filtered** with the same predicates as `temp/success_probe.py`: lift = any step
  with `cube_z - object_start_height > 0.05` and `|cube_z - dynamic_goal_pos[2]| < 0.05`; reach =
  `min ||site_xpos[gripper] - dynamic_goal_pos|| < 0.05`. Episodes shorter than `seq_length + 2` are dropped
  (`TrajectoryBuffer.sample` would raise `IndexError`).
- **`replay_buffer["train"]["z"]` is zeros** because `relabel_ratio = 1` replaces every train z inside
  `update()`; the key only has to exist. Cost is `n * z_dim * 4` B (z_dim = **100**).
- Defaults now enforce the two upstream fixes: `--seq-length 8` and `--expert-asm-ratio 0.2` /
  `--train-goal-ratio 0.6` (prints the resulting mixture, and warns if `expert_asm_ratio <= 0`, which would
  silently disable CPR).
- Expert rollouts are cached per source (`expert_lift_center.npz` …), so the ~10 min of rollouting is paid once
  and `--regen-expert` forces a redo.
- Eval defaults to all six task slots, i.e. FB-CPR is scored on every position once the per-position runs land.

Not implemented (stage 3): the online FB-CPR driver — `agent.act(obs, z=context)`,
`maybe_update_rollout_context(z, step_count)` (`update_z_every_step = 150`), `use_mix_rollout`,
`agent.update(replay_buffer, t)` every `update_agent_every` steps, `train.extend` of the agent's own transitions,
plus storing that rollout's `z` and `step_count` as upstream does at
`metamotivo/examples/fbcpr_train_humenv.py:283-306`.

## F. FB-CPR smoke evidence + the stats-pairing bug (2026-12-05 17:11 UTC)

Smoke 1/2 on CPU exposed a real bug in `temp/fb_cpr_train.py`: the **policy** path had a
per-position -> default fallback, but `stats_path` was built from the per-position suffix only
(`vec_normalize_lift_center.pkl`), which does not exist until the sweep finishes. The script printed
"no VecNormalize stats … the policy will see un-normalized obs" and every lift expert source came back
empty (`kept 0/3`, success 0%) — the saved `tqc_so101_lift.zip` is only good *with* `vec_normalize_lift.pkl`.
Fixed by resolving ONE stem and using it for both `{algo}_so101_<stem>.zip` and `vec_normalize_<stem>.pkl`.

After the fix (2 episodes/source, `--expert-max-attempts 8`, all five slots falling back to
`tqc_so101_lift.zip`): center kept 2/4 (50%), left 2/3 (67%), right 2/2 (100%), farleft 2/2 (100%),
farright 2/2 (100%), reach 2 (cached). CPR terms are live in the log: `disc_loss`, `disc_expert_loss`,
`disc_train_loss`, `disc_wgan_gp_loss`, `Q_discriminator`, `mean_disc_reward`, `critic_loss`, and
`orth_loss_offdiag` 1975 -> 364 while `orth_loss_diag` stays −100 (= −z_dim, z_dim 100).
`q_loss` reports exactly 0.0 in every FB-CPR log line — worth a glance at `fb_cpr/agent.py` if the
critic ever looks stalled (critic_loss itself moves: 0.37-0.84).

Queuing: `temp/fb_queue.sh` waits for `logs/pos_sweep.done`, checks the six merged datasets, then runs
stage A offline FB on GPU 2 (`FB_STEPS`, default 4 000 000 updates) and stage B FB-CPR
(`CPR_STEPS`, default 2 000 000) — **stage B is gated behind `RUN_CPR=1`** because the operator chose
"Queue FB only": review `logs/fb_offline.log` eval curves before spending more GPU on CPR.
Companion watcher `temp/health_watch_fb.sh` is format-agnostic (the FB metric dicts carry no step field),
so progress is tracked by live-log mtime; it exits 2 only on a dead queue pid, a vanished NAS marker,
Traceback/OOM in the FB logs, ~40+ min of silence, or local disk < 3 G.

## G. `--expert-in-train-buffer` + the action/reward off-by-one (2026-12-05 17:50 UTC)

`temp/fb_cpr_train.py --expert-in-train-buffer` also appends the successful expert episodes to the FB
**train** DictBuffer as success-weighted data. `roll_out_expert` now records, per kept episode, the same
per-step companions `src/train.py:DatasetCollector._on_step` writes (`info["physics"]` = qpos+qvel,
`info["task_id"|"episode_id"|"cube_focus_idx"]`, the executed action, the raw reward, the done flag); the
expert cache npz gained those keys (an old cache without `actions` is skipped for the train buffer with a
warning, not silently half-used). `expert_train_rows()` rebuilds them in exactly `load_data()`'s shape —
seams dropped by `np.flatnonzero(~term[:-1])`, `cube_pos_idxs` from the slot, reward scaled by
`LIFT_REWARD_SCALE = 1/8` / `REACH_REWARD_SCALE = 1/2.5` — and dims are validated against the collected
dataset (physics 38 / action 7) before `extend`. Buffer capacity is `n + n_expert` upfront, and each block
gets its own `z` zeros placeholder.

**Found while doing this: the collected rows carry action and reward one step behind the state pair.**
`DatasetCollector._on_step` writes, inside one `env.step(a_t)`, the post-step `info["fb_obs"]`/`info["physics"]`
*and* `a_t`, so stored row t = `(s_{t+1}, a_t, r(s_t,a_t))`. `load_one` pairs row t with row t+1, i.e. the
state pair `(s_{t+1}, s_{t+2})`, whose acting action is `a_{t+1}`. Measured on a live 50k lift chunk:
per-joint max `|corr(qpos[t+1]-qpos[t], a)|` = **0.335 with action[t+1] vs 0.186 with action[t]** (the
`raw_motor_ctrl` variant was inconclusive — IK smoothing, max |corr| ~0.13 either way).
Operator chose **"Fix both (+1 now)"**, so `src/fb_train.py:load_one()` now reads `action[idx + 1]` and
`reward[idx + 1] * reward_scale`. Safe by construction: the seam mask guarantees `idx <= N-2` (measured
`idx.max() = 49998` on a 50k chunk, 49 750 kept rows = 50 000 − 250 seams for `max_episode_steps = 200`).
`terminated` is deliberately **not** shifted: under the +1 convention the last transition of an episode would
land on a *time-limit truncated* state and be marked terminal, cutting FB's bootstrapping on episodes that
were only cut off — upstream drops those transitions instead (`indexes = ~done`). Stage A (queued) and
stage B both pick up the corrected loader; the expert rows already used the FB-correct convention.

Also updated: `temp/fb_queue.sh` caps stage A at `FB_MAX_HOURS=10` wall clock (`timeout -k 60 -s INT`,
rc=124 reported as a cap hit) because measured FB throughput on GPU 2 under five-way contention is
26.8-29.3 updates/s, which would make 4M updates ~40 h.

Smoke evidence (CPU, 60 updates, `--expert-episodes 2 --expert-max-attempts 6`, reach-only data since the five lift sets
are not merged yet): `🧪 --expert-in-train-buffer: +2188 successful-expert transitions (0.44% on top of the
495000 collected ones)` and `✅ Buffer ready with 497188 transitions.` — dims validated, both `extend` calls
accepted, CPR terms and both eval tasks live. Note the padded terminal flag plus the truncation flag drop 2
rows per expert episode, which matches upstream dropping done transitions.

## H. Stage 1 dataset collection — COMPLETE (2026-12-05 21:59:55 UTC)

Five 1M-step forced-position lift runs + the earlier 500k reach run, all rc=0. Final probe (20
deterministic episodes each, env's own predicates):

| position | success | mean reward (min/max) | final eval | run id |
| --- | --- | --- | --- | --- |
| center   | 20/20 | 1370.08 (662.74 / 1459.78) | 1431.40@1M | ue7f12dy |
| left     | 20/20 | 1374.86 (1344.56 / 1383.51) | 1356.90@1M | se32hcb7 |
| right    | 19/20 | 1256.53 (363.58 / 1361.36) | 1321.90@1M | l72xxhqv |
| farleft  | 20/20 | 1364.07 (1246.21 / 1388.89) | 1233.04@1M | 8lkbwgz4 |
| farright | 20/20 | 1396.49 (1392.59 / 1400.15) | 1388.87@1M | bgtiehyp |

Datasets on NAS `data/fb/`: `reach_merged.npz` 500 000 rows, and `center|left|right|farleft|farright/lift_merged.npz`
1 000 000 rows each (~767 MB apiece, 3.9 G total); verified shapes `observation (1e6,65)`, `action (1e6,7)`,
`reward (1e6,)`, `terminated (1e6,)`, `physics (1e6,38)`. Renders: 20 lift clips (4 per position) + 5 PNGs, plus
the earlier reach/lift-1M sets = 28 clips, 7 PNGs total, all archived to `$NAS/runs_archive/pos_sweep/`.

Stage 1 FB training started 22:01:48 UTC: `✅ Buffer ready with 5469987 transitions.` (expected 5 474 500 after
seam filtering = 499 500 reach + 5×995 000 lift; the extra 4 513 dropped rows are env-level `terminated=True`
seams, so the filter is behaving). Throughput once the sweep released the GPU: 100-140 it/s, so 4M updates
≈ 8-11 h and the `FB_MAX_HOURS=10` cap may clip it around ~3.6M — checkpoints every 100k updates make that
harmless. Eval every 100k updates ≈ every 17 min.

## I. FB hyper-parameters vs the reference driver `metamotivo/examples/fb_train_dmc.py` (checked 2026-12-06)

Answering "are the obs normalized / did you use the repo defaults?" — `src/fb_train.py:45` sets
`model.norm_obs = True`, so **observations ARE normalized inside FBModel** (that suspicion of mine was wrong);
the reference driver sets `norm_obs = False` because DMC observations are already bounded. Field-by-field diff
against `create_agent_config()` in `fb_train_dmc.py:40-95` (library defaults from `FBAgentConfig()`):

| field | reference (dmc) | ours (`src/fb_train.py:41-73`) | library default |
| --- | --- | --- | --- |
| `model.norm_obs` | **False** | **True** | True |
| `model.seq_length` | 1 | 1 | 1 |
| `archi.z_dim` | 100 (walker/pointmass), 50 (cheetah/quadruped) | 100 | 100 |
| `archi.b.hidden_dim` / `hidden_layers` | 256 / 2 | **512** / 2 | 256 / 2 |
| `archi.f.hidden_dim` / `hidden_layers` | 1024 / **1** | **512** / **3** | 1024 / 1 |
| `archi.actor.hidden_dim` / `hidden_layers` | 1024 / **1** | **512** / **2** | 1024 / 1 |
| `train.lr_f / lr_b / lr_actor` | 1e-4 / 1e-4 / 1e-4 (1e-6 only for pointmass) | 1e-4 / 1e-4 / 1e-4 | same |
| `train.ortho_coef`, `train_goal_ratio`, `fb_pessimism_penalty`, `actor_pessimism_penalty` | 1, 0.5, 0, 0.5 | identical | 1, 0.5, 0, 0.5 |
| `train.discount` | **0.98** (0.99 only for pointmass) | **0.99** | None |
| `train.batch_size` | 1024 | 1024 | 1024 |
| reward handling in `load_data` | **raw rewards, no scaling** (`:96-123`) | **÷8 lift, ÷2.5 reach** | n/a |
| `num_train_steps` / `eval_every_steps` / `num_eval_episodes` | 3M / 100k / 10 | 4M / 100k / 5 | 4M / 10k / 5 |

Reading the metrics correctly (`metamotivo/metamotivo/fb/agent.py:204-207`): with
`diff = Ms - discount*target_M`, `fb_offdiag = 0.5*Σ(diff·off_diag)²/off_diag_sum` and
`fb_diag = -mean(diag(diff))·num_parallel`. At batch 1024 `off_diag_sum ≈ 522 700`, so `fb_offdiag ≈ 5000`
means the **RMS off-diagonal residual of `diff` is ≈ 100**, i.e. the same order as `M1 ≈ 120` — the identity
structure FᵀB is not being fit, but this is an *unsolved regression*, not numerical explosion: with γ = 0.99
the natural magnitude of M is ~1/(1−γ) = 100, so off-diagonal residuals of order 10² are the problem's natural
scale. The reach-only CPU smoke showed the structure developing fast (`fb_diag −11.96 → −102.3`,
`fb_offdiag 18 → 77`) on a 500k-row buffer; on the 5.47M-row 6-task mixture it has not at 2.1M updates.
Suspect list, in order: (1) γ = 0.99 inflates the target scale ~4× vs the reference's 0.98; (2) `f` is 3 hidden
layers of 512 where the reference uses 1 of 1024 — deeper/narrower F is the usual source of unstable FᵀB;
(3) `norm_obs = True` on top of already-normalized 65-dim `fb_obs` (the obs already contain normalized-ish
joint/cube terms); (4) reward ÷8 vs raw changes the return scale the identity must match.

## §J 2026-12-06 08:25 UTC — disk-full death, resume support, restart (measured)

**Death, not divergence.** Both GPU-2 trainers stopped together at ~08:25 UTC. `df /` reported 7.4 MB free
(1.8 TB volume, 100 %). `logs/fb_offline.log` (8.7 MB) and `logs/fb_cpr.log` (7.1 MB) both end with
`Traceback (most recent call last):` → `Error in sys.excepthook:` → `Original exception was:` →
`--- Logging error ---`. Progress at death: FB **1 275 952/3 000 000** (3:57:19), FB-CPR **486 520/2 000 000**
(3:30:29). Watchers logged `!!! ALARMS: … local disk down to 0 G` only on the *next* 20-min snapshot, i.e. after
both processes were gone.

**Nothing important lost.** NAS kept `checkpoints/fb_offline_ref/{checkpoint,best checkpoint}` (avg 166.58) and
`checkpoints/fbcpr_run1/{checkpoint,best checkpoint}` (avg 65.55). FB metric history also survives in
`$NAS/runs_archive/fb_wandb/wandb/offline-run-20261206_042603-v419m48x`. **FB-CPR raw metric lines are gone**:
that script leaves `use_wandb` off, so its only copy was the text log — and my `PY=/tmp/argvtest/echo_py` argv
dry run reused the production `> logs/fb_cpr.log` redirect and truncated it to 642 B (the FB log likewise to
463 B). Snapshot PNGs were copied first: `renders/fb_offline_part1_1.23M.png`,
`renders/fb_cpr_part1_465k.png`. Lesson recorded in AGENTS.md: never dry-run into a production log path.

**Resume implemented.** `TrainConfig` gained `resume_from`, `resume_step`, `initial_best_avg_reward`
(`src/fb_train.py:272-282`); `Workspace.__init__` loads with `FBAgent.load`; `train_offline` now runs
`range(resume_step, resume_step + num_train_steps)` so eval/checkpoint cadence and the plot axis continue on the
original update axis. `temp/fb_cpr_train.py` gained `--resume-from/--resume-step/--initial-best-avg` and loads
`FBcprAgent.load(...)` **inside `FBcprWorkspace.__init__`** (never via `TrainConfig.resume_from`, because the
parent would call `FBAgent.load` and `FBAgent(**FBcprAgentConfig-dict)` raises on the critic/discriminator
keys). Caveats: `z_buffer` is not saved; the CPR critic/discriminator optimizer state is not restored
(`FBcprAgent` inherits `FBAgent.load`).

**Smoke evidence (CPU/GPU, 3 and 2 updates).** FB: `⏩ Resuming agent from …/fb_offline_ref/checkpoint at
update 1200000` → `update axis 1200000..1200003` → eval avg **271.54** (1 episode/task, so noisy, but well above
the recorded 166.58 best). FB-CPR: `⏩ Resuming FB-CPR agent from …/fbcpr_run1/checkpoint at update 400000` →
`✅ Expert buffer ready: 360 episodes` → `Buffer ready with 5535627 transitions.` → `update axis 400000..400002`
→ eval avg **66.74**.

**Relaunched 08:40 UTC** with `temp/fb_run_v2.sh` (FB_STEPS=1800000, RESUME_FROM=…/checkpoint, RESUME_STEP=1200000,
INITIAL_BEST_AVG=166.58) and `temp/fbcpr_run.sh` (CPR_STEPS=1600000, RESUME_STEP=400000, INITIAL_BEST_AVG=65.55);
both keep the 10 h `timeout -k 60 -s INT` cap and refuse to start if
`$RESUME_FROM/model/model.safetensors` is missing, so a resume can never silently become a from-scratch restart.
Verified live: `update axis 1200000..3000000` and `update axis 400000..2000000`, GPU 2 18.0 GB / 22 %.

**Disk relief.** `uv cache clean` = 18.0 GiB (84 004 files) + `~/.cache/pip` 1.6 GiB → `~/.cache` is 508 MB.
Still only ~4 G free: `/tmp` holds 14 G (ours: `run_lab` 5.7 G, `verify_supplementary` 5.7 G, both from Nov 22;
`sam`'s `edgar-crawler` 400 M, `ecappiell`'s `gapf_vision_3_0` 250 M) and `jdk` runs a 32-day vLLM job. Repo local
total 8.7 G, of which `.venv` is 7.9 G. Watchers now snapshot every 10 min, alarm at < 8 G and < 3 G, and mirror
both live logs to `$NAS/runs_archive/live_logs/`.

## §K 2026-12-06 19:35 UTC — three-policy success comparison, and how noisy the evaluation is

*Correction first:* a claim earlier in this session that this §K table "is written" was **false** — the file ended
at §J (540 lines) until this append. Verified with `rg -n '^#+ ' temp/fb_prep_plan.md | tail`.

**Success rates from the probe (`temp/fb_success_probe.py`, predicates identical to `temp/success_probe.py`).**
Only episode counts are trustworthy across policies; per-episode rewards are not (see noise below).

| policy | lift episodes succeeded | reach | note |
| --- | --- | --- | --- |
| TQC RL (this task's runs) | **18/20** lift 1M | **19/20** | the only policies that solve either task |
| FB `fb_offline_ref/best checkpoint` | **16/140** (left 3/20 + 8/40, far_left 3/20 + 8/40, center/right/far_right 0) | 0/20 | every success scored 870-927 dense reward |
| FB-CPR `fbcpr_run1/best checkpoint` | **0/200** | 1/40 | left max lift 59.6 mm; far_right mean reward **754.83** with max lift **2.7 mm** |
| FB-CPR `fbcpr_run1/checkpoint` (final 2.0 M) | **1/20** far_right (mean 553.83, max 940.13), 0 elsewhere | — | beats its own reward-selected best; `held_high_at_end 1` on eps 0/1/9 |

**Clips that exist** (`renders/`, 200 frames each): `lift_far_right_fbcpr_final_ep9_rew940_success1.mp4`,
`…_ep0_rew860_success0.mp4`, `…_ep1_rew926_success0.mp4` (19:30); `lift_left_fb_offline_ref_ep11_rew917_success1.mp4`;
`lift_left_fbcpr_snap_ep11_rew765_success0.mp4` (19:31, written before that process segfaulted on the next
episode); `lift_left_fbcpr_snap_ep11_rew156_success0.mp4` + `…_ep14_rew157_success0.mp4` (19:32, CPU pass);
`reach_fbcpr_snap_ep18_rew80_success1.mp4` (the only CPR reach success); plus `lift_{center,far_left,left,right}_fbcpr_snap_ep0`
and `reach_fbcpr_snap_ep0` failure clips.

**Evaluation noise, the finding that matters for reading the table.** Same weights, same `--seed 0`, same episode
index 11 of `lift_left`: reward **765** with `--device cuda` vs **156** with `--device cpu`. z is inferred from a
replay subsample (`--num-inference-samples`, default 50 000), so the policy's zero-shot behaviour depends on that
subsample and its device, not only on episode sampling. Within one device+config the probe does reproduce (two
independent 20-episode GPU passes of `lift_left` both gave 3/20, mean 242.82).

**Measured (task `bbfe8c92e`, 19:34-19:37 UTC): the subsample alone is enough to move an episode.** Same weights,
same `--seed 0`, same GPU, only `--num-inference-samples` changed, 5 episodes of `lift_left`:

| N | ep0 | ep1 | ep2 | ep3 | ep4 | mean | success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 000 | 714.70 | 254.43 | 580.26 | 581.57 | 254.41 | 477.07 | 0/5 |
| 10 000 | 772.89 | 195.10 | 485.31 | 484.65 | 193.49 | 426.29 | 0/5 |
| 200 000 | 472.48 | 261.60 | 591.95 | 593.31 | 263.69 | 436.61 | 0/5 |

`max_lift` swings by an order of magnitude from the same change (ep2: 15.1 mm / 37.0 mm / 6.1 mm). Two side
observations: episodes 1≡4 and 2≡3 agree to within ~1 point, so the policy falls into a handful of attractor
behaviours rather than 5 distinct ones — episode diversity is smaller than the episode count suggests; and the
success **count** stayed 0/5 in all three, so counts are far more stable than per-episode rewards. Read the table
above as counts, not as individual episode trajectories.

**Render crashes.** `rc=139` with the traceback at `mujoco/rendering/classic/renderer.py:205 render` ←
`src/environment.py:301` ← the probe's `env.render()`. It is the first render call that dies (57 s in), while a
standalone EGL render of `simulation/scene.xml`, of `SO101ReachEnv`, and of `SO101LiftEnv(forced_cube_pos_idx=4,
forced_cube_focus_idx=0)` with torch CUDA active all return `(480, 640, 3)` fine in the same shell. `--device cpu`
worked twice where `--device cuda` segfaulted — cheap workaround for clip jobs.
