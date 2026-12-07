# Audit FB — resolved C1–C6, open review bugs R1–R11, next steps

Date: 2026-12-07 (updated after second review cross-checked against `~/crossembodiment`).
Status: **C1–C6 code fixes are implemented and smoke-verified; their detailed
historical write-ups have been removed from this file.** What remains from C1–C6 is
measurement work (fresh FB-CPR retrain, Phase 5 latent reruns, Phase 6 comparison),
listed in "What you need to do next" at the end.
**Update 2026-12-07: the R1–R11 code fixes below are also implemented and smoke-verified**
(`temp/smoke_audit_fixes.py` section E, all PASS; plus one real 1-generation single-z reward
search at refs=2 and a two-process `roll_out_expert` reproducibility check). The measurement
steps (fresh FB-CPR retrain, affected latent reruns, Phase 6 comparison) remain open.
This file now records only:

1. a condensed record of the resolved C1–C6 (below),
2. the open bugs found in the second review, **R1–R11 by priority**, each with the
   exact fix, and
3. the ordered next-steps checklist.

Evidence for the resolved items (already run, kept out of this file):
`temp/audit_2026-12-07/final/scripts/smoke_rewards.py` (reward farming, xy-blindness,
z-only predicate, reach goal dependence), `.../smoke_cpr_discriminator.py`
(discriminator saturation on `fbcpr_run1`), `.../analyze.py` →
`results/analysis.json`, `temp/smoke_audit_fixes.py` (all PASS for the C1–C6 fixes),
full ranked report in `temp/audit_2026-12-07/final/REPORT.md`.

## Resolved C1–C6 (condensed record — do not re-implement)

| Item | Fix that is in the tree | Smoke / evidence | Remaining obligation (not a bug) |
|---|---|---|---|
| C1 discriminator zero-z negatives | `CorrectedFBcprAgent` in `temp/fb_cpr_train.py` samples mixed-z and relabels **before** `update_discriminator`; `relabel_ratio != 1` raises in agent `__init__` and `main()` | Spy smoke: mixed-z before discriminator every update, `\|train_z\|=10`, losses not saturated | **Fresh FB-CPR retrain** (see Next steps). Do not resume `fbcpr_run1` |
| C2 reward-gamed checkpoint selection | `Workspace.eval` (`src/fb_train.py`) logs per-task success-v2, legacy z-only, held-high, max-lift, min-goal-dist; saves separate `success checkpoint` (success primary, reward tie-break); seeded eval resets and seeded/slot-stratified inference sampling | `is_better_success` unit checks in `temp/smoke_audit_fixes.py`; Phase 2 re-score done | None for existing weights. Optional dense-reward redesign is a separate project (see Next steps) |
| C3 fixed-z reach evaluation | `temp/fb_success_probe.py` infers z per episode after reset (seeded); latent drivers label Track F and report `reward_trackP` (Track P) in the single-z driver | Reach z changes with episode goal (smoke section C) | Phase 5 reruns under Track F/P labels |
| C4 lift inference reward height-only | Phase 1: goal band [0.19, 0.24] m × `exp(-‖cube_xy − slot_xy‖/0.075)` in `SO101LiftEnv._compute_fb_reward`; seeded + slot-stratified inference sampling | Smoke section A values pass (band edges = 1.0, xy-offset penalised, wrong slot = 0) | Phase 2 (store `dynamic_goal_pos`, recollect, retrain both) is **optional and separate** — not required |
| C5 z-only lift success | Success v2 (`lifted >0.05` **and** xyz distance < 0.05) in env sparse `is_goal`, `hold_signal` soft+strict (`src/latent_search/so101_latent_search.py`, seq inherits), both success probes, latent eval sites, FB-CPR expert filter | Cube at goal height +0.25 m in x: strict 0, soft ≈0.17 (smoke section A) | Drop the legacy z-only column after the Phase 2 transition pass (cleanup, Next steps) |
| C6 align as decision objective | Both latent drivers default `--objective reward`; `align`/`both` refuse to start without `--allow-align-objective`; held-out acceptance gate (`acceptance_gate`/`adopted`) in both drivers; align kept as diagnostic column | Gate code in `so101_latent_search.py` / `so101_seq_search.py` | Phase 5 reruns under reward/hold + gate |

Phase 2 re-score (done 2026-12-07, logs in `logs/phase2_rescore_2026-12-07/`):
20 episodes/task, seeded, per-episode z with the C4 fix. Result: **lift success v2 is
0/200 for every variant** (FB best/final, FB-CPR best/final); reach Track-P success is
5/20, 2/20, 1/20, 0/20 respectively. FB-CPR rows measure the *old* weights only and do
not rehabilitate the old FB-vs-CPR comparison.

Standing reminders (still in force):

- Do not quote old fixed-z reach numbers or the old FB-vs-CPR comparison.
- Do not select checkpoints by dense reward alone; do not compare raw reward across tasks.
- Do not adopt a latent because align is lower; adopt only via the held-out gate.
- Keep the `relabel_ratio == 1` guard, or the C1 bug silently returns.
- Do not bundle a dense-reward redesign or C4 Phase 2 into the C1 retrain.

## Retrain / rerun summary for R1–R11

| Bug | Retrain FB? | Retrain FB-CPR? | Rerun latent search? |
|---|---|---|---|
| R1 env aliasing | No | No | **Yes — affected cells only** (single reward/hold at refs<4) |
| R2 resume success seeding | No | No | No (fix before any resume) |
| R3 `.gitignore` | No | No | No |
| R4 `run_rl.py` cleanup scope | No | No | No (unless a needed checkpoint was already deleted) |
| R5 align frame-0 / early-term mean | No | No | No — rescore columns only if quoting absolutes |
| R6 reach horizon denominator | No | No | No — rescore absolutes only; ranking unchanged |
| R7 expert seed offset | No | No | No (fix before any expert-cache regeneration) |
| R8 TA / CMA-ES / antithetic port gaps | No | No | No results exist (loud crashes) |
| R9 `selection_metric` unvalidated | No | No | No |
| R10 `_compute_fb_reward(None)` | No | No | No |
| R11 `which` dead parameter | No | No | No |

The only mandatory retrain anywhere in this file remains the C1 fresh FB-CPR run.

---

## Open bugs by priority

### R1 (High) — Batched reward/hold costs share env objects between candidates

**Where:** `src/latent_search/so101_latent_search.py:403` (`return_cost`), `:437`
(`hold_cost`), env pool built at `:628` (`args.slots * len(refs)`), defaults
`--slots 16` (`:836`), `--ref-episodes 2` (`:852`), `--objective reward` (`:855`).
Same pattern in `src/latent_search/so101_seq_search.py:202,224` (`return_r`/`hold_r`
env selection) feeding the lockstep `rollouts_batch` (`:122-166`).

**What the code does now.** For each cost seed `k`, candidates are assigned envs by
`self.envs[(i * len(cost_seeds) + k) % len(self.envs)]`. With the defaults
(16 candidates, 4 cost-seeds, pool = 16×2 = 32), that index list is
`[0,4,8,...,28, 0,4,8,...,28]` — only **8 distinct envs for 16 candidates**.
Candidates 0 and 8 (etc.) receive the *same Python env object* in one lockstep
batch. Upstream cannot do this: `BatchRollout.run` asserts one latent per internal
slot (`~/crossembodiment/crossembodiment/rollout.py:102`) and the sim owns distinct
bodies per slot (`problems.py:99,137`); `--eval-z` pads batches to the exact slot
count (`problems.py:315-317`). The adapter invented the modulo allocation when it
reimplemented lockstep rollouts over scalar MuJoCo envs, without a distinctness check.

**Why it is a problem.** The lockstep loop steps `envs_k[i]` for candidate `i` at each
timestep, sequentially in Python. When two list entries are the same object, candidate
8's first action is applied to the state *after* candidate 0's first action, and both
candidates then share one interleaved trajectory for the rest of the horizon. Their
returns/hold signals are therefore computed from each other's actions — the search
ranks candidates by corrupted costs, silently. General condition: aliasing occurs iff
`n_candidates > len(envs) / gcd(stride, len(envs))`. For the single-z defaults
(stride 4, pool 16·refs) that is refs = 1, 2, 3 (distinct 4/8/12 < 16); refs ≥ 4 is safe.

**Affected / unaffected existing results.**

- Affected: any single-z `reward`/`hold` search run with refs < 4 (including the
  driver defaults). Its searched latent and curve are invalid.
- Safe: R5 and hold-probe single-z runs (drivers used `--ref-episodes 4`);
  all seq LSO driver runs (n=16/32/64, refs 2/4, 4 cost-seeds ⇒ distinct = candidates
  in every case, verified); all align-objective searches (sequential scoring, env
  reset/restored per rollout); all eval rows (`eval_z`/`eval_seq`, one env, sequential).

**Exact fix.**

1. Add a fail-loud distinctness assert at every lockstep entry point
   (`return_cost`, `hold_cost`, seq `rollouts_batch`):
   `assert len({id(e) for e in envs_k}) == len(envs_k)`.
2. Fix the allocation. Seed batches run sequentially and every env is reset at batch
   start, so the same first `n` envs can be reused for every seed:
   `envs_k = self.envs[:n]` in `return_cost`/`hold_cost`, and in seq
   `return_r`/`hold_r` use `self.envs[:len(Z)]` for every cost-seed batch.
   Keep the align paths unchanged (sequential reuse is correct there), but the
   `rollouts_batch` assert protects them anyway.
3. Regression test: with defaults (slots=16, refs=2, seeds=4) assert the selected
   env ids are distinct for all `k`; e.g. a fake-env unit test on the allocation
   expression, plus one real generation of `--objective reward` with the assert on.

**Effect:** rerun only the affected single-z cells after the fix. No retrain.

### R2 (Medium) — FB-CPR resume does not seed the success-best selector

**Where:** `temp/fb_cpr_train.py:111-113` (only `--initial-best-avg` exists) and
`TrainConfig(...)` at `:652-663` (passes `initial_best_avg_reward` only);
fields/defaults at `src/fb_train.py:294-295`, consumed at `:366-367`, used at
`:580-592`.

**What the code does now.** Plain FB resume works: tyro exposes
`--initial-best-success-rate/-reward`. The FB-CPR driver never passes them, so on
resume both stay at `-inf`.

**Why it is a problem.** On resume from `<work-dir>/checkpoint` (the latest weights,
not the success-best), the first eval (at `t = resume_step` when divisible by
`eval_every_steps`) compares against `-inf` and overwrites `success checkpoint` with
the resumed weights' success — even if the previously saved success-best was better.
The reward tie-break seeding that *is* wired (`--initial-best-avg`) only protects
`best checkpoint`, in the wrong units for this selector. Scenario: the corrected
FB-CPR run (Next steps) dies at a disk-full event at update 1.2M and is resumed;
its first eval can silently destroy the best success checkpoint saved so far.

**Exact fix.**

1. In `fb_cpr_train.py:parse_args`, next to `--initial-best-avg` (`:111`), add:
   `--initial-best-success-rate` (float, default `-inf`) and
   `--initial-best-success-reward` (float, default `-inf`).
2. Pass both into the `TrainConfig(...)` construction (`:652`):
   `initial_best_success_rate=args.initial_best_success_rate`,
   `initial_best_success_reward=args.initial_best_success_reward`.
3. Optional guard: if `args.resume_from` is set and the success rate is still
   `-inf`, print a warning that the first eval may overwrite `success checkpoint`.

**Verification:** construct the parser/args with resume values and assert the
`TrainConfig` fields equal them; integration check — resume a tiny run with
`--initial-best-success-rate 0.9` and confirm no `success checkpoint` is written by
an eval scoring below 0.9.

**Effect:** no retrain/rerun. Fix before the first resume of the *corrected* run;
the fresh C1 run itself is unaffected.

### R3 (Medium-low) — `.gitignore` does not cover the artifacts that are present

**Where:** `.gitignore:15-18` (`data/*.npz` etc. match only directly under `data/`).

**What is on disk:** `git check-ignore` confirms `renders/x.mp4` and
`data/lift/x.npz` are **not** ignored. Currently non-ignored untracked: 436 files
under `renders/` (187 MB), `data/lift/lift_chunk_0.npz`, and the embedded
`metamotivo/` checkout — 531 untracked files total.

**Why it is a problem.** A routine `git add .` stages 187 MB of mp4/png artifacts and
dataset chunks into history, where removing them later requires a history rewrite.
`metamotivo/` is worse: it is a nested checkout that Python does not import
(site-packages wins) and pyright excludes — committing it accidentally adds a
duplicate package/gitlink nobody intended.

**Exact fix.** Append to `.gitignore`:

```gitignore
renders/
data/**/*.npz
data/**/*.pkl
data/**/*.pth
data/**/*.data
metamotivo/
```

(`metamotivo/` only if no deliberate vendored commit is planned — that is the
current intent per `AGENTS.md`; decide explicitly, don't drift into it.)
Verify with:

```bash
git check-ignore -v renders/x.mp4 data/lift/x.npz metamotivo/x.py
git status --short   # file/byte counts should drop by ~437
```

Do **not** blanket-ignore `temp/` — `temp/fb_cpr_train.py` and the sweep drivers
live there and are meant to be committed selectively.

**Effect:** none on results or training.

### R4 (Medium-low) — `run_rl.py` cleanup deletes other runs' rolling checkpoints

**Where:** `temp/run_rl.py:135-157` (`clean_intermediate_checkpoints` scans *every*
directory under `src/models/`), called at `:230-232` after `train_agent()` returns.

**Why it is a problem.** The documented usage is concurrent: `pos_sweep.sh` runs five
1M-step collections side by side, each with `--rolling-checkpoint` for crash
resilience. The first run to finish prunes (keep=0) the intermediate checkpoints of
the other four still-running runs — and of any unrelated manual run in `src/models/`.
If a still-running job then crashes, its only resume point is gone. Finals and
EvalCallback best models are not touched, which is why this went unnoticed.

**Exact fix.** Scope cleanup to the directory created by *this* process:

1. In `main()`, before `train.train_agent()`, snapshot
   `before = set(os.listdir(base))` where `base = abspath(join(cwd, cfg["LOG_DIR"]))`.
2. After training, compute `new = [e for e in os.listdir(base) if e not in before]`.
3. Call a scoped variant `clean_intermediate_checkpoints(cfg, run_dirs=new)` that
   prunes only those directories. If `len(new) != 1`, print a warning and delete
   **nothing** (safe default) instead of falling back to scanning all dirs.

**Verification:** unit-style check with two fake run dirs containing
`rl_model_<N>_steps.zip/.pkl` files: scoped cleanup empties the target dir and
leaves the other untouched.

**Effect:** no retrain, unless a needed rolling checkpoint was already deleted —
check before relying on an old run's intermediates.

### R5 (Low-medium) — Single-z align cost counts frame 0 and truncates on early termination

**Where:** `src/latent_search/so101_latent_search.py:334` (`Bg` includes frame 0),
`:360-373` (`rollout_obs` includes the restored start frame), `:475`
(`1 - cos_per_frame(...).mean()`; `cos_per_frame` in vendored `bfm_align.py:72-75`
truncates to `min(len(Bs), len(Bg))`).

**Why it is a problem.** Two deviations from upstream and from the seq adapter:

1. Frame 0 is (almost) identical on both sides, so every cost is multiplied by
   ~(steps−1)/steps. References with different step counts are diluted differently,
   and absolute values are not the upstream quantity (upstream excludes the start
   frame via `frame_offset=1`; seq does the same at `so101_seq_search.py:112`).
2. If a rollout terminates early (lift cube fallen), the sequence is short and the
   mean runs over only the frames that happened — a candidate that falls at step 3
   is scored on 3 good frames, not penalised for the missing 56. Seq align pads
   terminated steps with score 0 (`so101_seq_search.py:187-188`); single align does not.

**Exact fix.** In `align_cost`, score only post-step frames with a fixed denominator:

```python
cos = cos_per_frame(embed(self.model, got[1:], self.device), self.Bg[j][1:])
full = np.zeros(ep.steps - 1)          # post-step frames: 1 .. steps-1
full[:len(cos)] = cos                  # frames after early termination stay 0
parts[i, j] = 1.0 - full.mean()
```

**Verification:** perfect replay (stored expert actions) must give cost 0.0; a
synthetic rollout terminating at step 3 of 60 must score ≈ `1 - (3·cos)/59`, not a
prefix mean. Then rescore `align_cost` columns from stored `z_all` if absolute
values are quoted.

**Effect:** no retrain, no search rerun required for decisions (align is diagnostic
since C6; the acceptance gate uses held-out reward/success, which are unaffected).
Align-searched latents from single-z lift cells could in principle have been
mis-ranked by early termination — those searches are already superseded by C6.

### R6 (Low) — Reach reward/hold costs use a horizon longer than the episode

**Where:** reach `max_episode_steps = 100` (`src/environment.py:797`); single-z
`--rollout-steps` default 200 (`so101_latent_search.py:862`), drivers pass 150;
denominators at `:421` (return) and `:457-458` (hold). Seq: `S` from
`--seq-steps` (`so101_seq_search.py:101`), drivers pass 150 for reach too.

**Why it is a problem.** Rollouts stop accumulating at truncation (step 100) via the
`alive` mask, but costs divide by the full `rollout_steps`. Best achievable reach
`hold_cost` is therefore ≈0.5 (at 200) instead of 0, and `task_cost` has the same
floor/compression. Within-task ranking is unchanged (constant scale), but absolute
costs are not comparable across tasks — contradicting the docstring claim that the
column "reads on the same scale as the align column." Upstream avoids this by
setting the sim limit to `SR+1` (`problems.py:771`).

**Exact fix.**

- Single-z: compute `self.effective_steps = min(rollout_steps, envs[0].max_episode_steps)`
  in `AlignProblem.__init__`; loop and divide by `effective_steps` in
  `return_cost`/`hold_cost`.
- Seq: cap `S = min(self.S, envs[0].max_episode_steps)` in `SeqAlignProblem.__init__`
  (sequences beyond step 100 are never used by reach eval anyway).

**Verification:** a perfect reach candidate now reaches hold_cost ≈ 0 and
task_cost ≈ 0 at the 250-point ceiling; lift values unchanged.

**Effect:** no rerun needed for rankings/searches already done; rescore absolutes
from stored latents if quoted.

### R7 (Low) — Expert-rollout seed is applied one attempt late

**Where:** `temp/fb_cpr_train.py:185-186`:

```python
obs = env.reset()
env.seed(seed + attempts)
```

**Why it is a problem.** SB3's `VecEnv.seed` only *stores* seeds for the next reset
("those seeds will only be passed to the environment at the next reset",
`stable_baselines3/common/vec_env/base_vec_env.py`). So attempt 1 runs with the
initial (unseeded) state, and attempt *n* is controlled by `seed + (n-1)`'s stored
value from the previous iteration — an off-by-one against the comment's intent.
`set_seed_everywhere(args.seed)` also runs only after the expert loop
(`temp/fb_cpr_train.py:664`), so attempt 1 is not reproducible from `--seed` at all.
(The latent-search README already records a lift frame-0 physics/obs mismatch in
the cached expert files; the restore path self-validates and selects
physics-vs-reset per episode, so search results are not invalidated by it.)

**Exact fix.** Use the SB3-intended order — seed first, then reset (the seed then
applies to *this* reset):

```python
attempts += 1
env.seed(seed + attempts)
obs = env.reset()
```

(SB3's `DummyVecEnv.reset()` in this version takes no seed argument; `seed()` +
`reset()` is the supported API.) Optionally move `set_seed_everywhere(args.seed)`
before the expert-source loop in `main()`.

**Verification:** run `roll_out_expert` twice in separate processes with the same
seed and small `keep`/`max_attempts`; first-episode `ep_lengths` and a hash of the
first frames must match across processes, and differ for a different seed.

**Effect:** no retrain. Cached expert episodes remain valid successful
demonstrations (FB-CPR consumes observation sequences only). Fix before any
`--regen-expert` regeneration if reproducibility of the cache matters.

### R8 (Low) — Optimizer port gaps: TA crashes, CMA-ES dependency, antithetic guard

**Where:** seq TA construction `so101_seq_search.py:375` uses vendored
`TrajectoryAdaptation` whose `ask` hardcodes 256 (`vendor/crossembodiment/optim.py:300`);
single CMA-ES via `single_latent_optimizer` (`so101_latent_search.py:690`, vendored
`CMAES` at `optim.py:188` does `import cma`); antithetic LSO has no even-`n` check
(upstream asserts it at `~/crossembodiment/crossembodiment/problems.py:759`).

**Why it is a problem.**

- `--algo ta` always fails on SO-101's 100-d latents:
  `ValueError: operands could not be broadcast together with shapes (1,5,100) (4,5,256)`
  (verified). The adapter already solved the identical problem for LSO via
  `LSOGeneric.ask` (`so101_seq_search.py:57-72`) but not for TA.
- `--algo cmaes` fails with `ModuleNotFoundError: No module named 'cma'` — and only
  after the expensive start-score computation (`so101_latent_search.py:673,690`).
  `pycma` is not in this repo's `.venv`.
- `--antithetic` with odd `--n` silently returns one fewer sample than intended
  (ask yields mean + 2·⌊n/2⌋ sequences), instead of failing fast like upstream.

**Exact fix.**

1. Add a `TAGeneric(TrajectoryAdaptation)` next to `LSOGeneric` overriding only
   `ask`, with `256` replaced by `self.mu.shape[1]` (arithmetic otherwise verbatim);
   use it in the seq `else` branch (`:375`).
2. In seq `main()`, right after `parse_args()`:
   `if args.antithetic and args.n % 2: p.error("--antithetic needs an even --n")`
   (mirror upstream assert, but as a CLI error before any loading).
3. In single `main()`, right after `parse_args()` and before `load_agent`:
   if `args.algo == "cmaes"` and `importlib.util.find_spec("cma") is None`,
   `p.error("--algo cmaes needs pycma (not installed)")`. Alternatively remove
   `cmaes` from `--algo` choices if the dependency is not going to be added.

**Verification:** seq `--algo ta --iters 1` smoke produces ask shape
`(n+1, S, 100)`; single `--algo cmaes` exits immediately with the clear message;
odd `--n --antithetic` exits at parse time.

**Effect:** none on existing results — all drivers used ES/LSO; no TA/CMA-ES
results exist to rerun.

### R9 (Low) — `selection_metric` is recorded but never enforced

**Where:** `src/fb_train.py:306` (field, default `"success"`), printed at `:457`,
both selectors run unconditionally at `:580-596`.

**Why it is a problem (downgraded).** By default the behaviour is exactly the audit
C2 rule (success primary), so this is not a correctness bug for normal runs. But
the field is a free string: `--selection-metric reward` or a typo is written to
`config.json` and printed in the log while selection silently remains
success-primary — the saved config then misdescribes how the checkpoint was chosen.

**Exact fix.** Stamp the audit semantics ("record of the frozen rule", not a
switch) and validate:

```python
# in TrainConfig, add __post_init__
def __post_init__(self):
    if self.selection_metric != "success":
        raise ValueError(
            f"selection_metric={self.selection_metric!r}: only 'success' is "
            "implemented (success-primary, reward tie-break); the field records "
            "the frozen rule, it does not switch selectors."
        )
```

**Verification:** `TrainConfig(selection_metric="reward")` raises; default
construction and CLI runs are unaffected.

**Effect:** none on existing runs/results.

### R10 (Low) — `_compute_fb_reward` handles `cube_pos_idxs=None` in only half the function

**Where:** `src/environment.py:527` (`focus = cube_focus_idxs.reshape(-1)`),
`:546-549` (xy term treats `None` as unknown slot), `:570-571`
(`pos_mask = (cube_pos_idxs == target_pos_idx)` dereferences `None`).

**Why it is a problem.** A direct caller following the new `None` branch
(unknown-slot semantics: height-only reward) crashes with `TypeError` whenever
`target_pos_idx != -1`, and crashes earlier if `cube_focus_idxs is None`.
Production paths (`Workspace.reward_inference`) always pass tensors, so nothing
currently breaks — but the half-implemented guard invites a future crash.

**Exact fix.** Make `None` mean "unknown" consistently:

```python
if cube_focus_idxs is None:
    is_b = torch.zeros(obs.shape[0], dtype=torch.bool, device=obs.device)
else:
    is_b = cube_focus_idxs.reshape(-1) == 1
...
if target_pos_idx != -1 and cube_pos_idxs is not None:
    pos_mask = (cube_pos_idxs == target_pos_idx).float()
else:
    pos_mask = torch.ones(obs.shape[0], 1, device=obs.device, dtype=torch.float32)
```

(Or, alternatively, delete the `None` branch and raise a clear `TypeError` —
pick one contract and test it.)

**Verification:** synthetic rows with `cube_pos_idxs=None, target_pos_idx=0` return
the height-only reward without crashing; `cube_focus_idxs=None` scores cube A.

**Effect:** none on existing results/retraining.

### R11 (Minor) — `load_expert_episodes(which=…)` parameter has no effect

**Where:** `src/latent_search/so101_latent_search.py:125,142`:

```python
return eps[:n_refs] if which == "longest" else eps[:n_refs]
```

**Why it is a problem.** Both branches are identical. No current caller passes
`which`, so nothing is wrong today — but a future caller asking for `which="first"`
silently gets longest-first episodes, the opposite of the request.

**Exact fix.** Implement the two modes and validate:

```python
if which == "longest":
    eps.sort(key=lambda e: -e.steps)
elif which != "first":
    raise ValueError(f"unknown which={which!r}: expected 'longest' or 'first'")
return eps[:n_refs]
```

**Verification:** tiny synthetic npz with episode lengths [10, 50, 30]:
`longest` → [50, 30], `first` → [10, 50], bogus value raises.

**Effect:** none on existing results (all callers use the default).

---

## What you need to do next (after the R-fixes)

Is the fresh FB-CPR retrain all? **No — it is the only *retrain*, but not the only
work.** In order:

### 1. Fix R1 first, then run regression smokes

- Implement R1's distinct-env assert + allocation fix. Add the defaults
  (slots=16, refs=2, seeds=4) distinctness check to `temp/smoke_audit_fixes.py`.
- Re-run `temp/smoke_audit_fixes.py` (must stay all-PASS) and add the cheap checks
  from R5–R8/R10/R11 (early-termination align mean, reach denominator ceiling,
  TA ask shape at dim 100, `None` handling, `which` modes).
- Fix R2 (resume seeding) and R9 (validate `selection_metric`) before any resumed
  or new training run. Fix R7 before regenerating the expert cache. R3/R4 are
  housekeeping — do R4 before the next concurrent sweep, R3 before the next commit.

### 2. Fresh FB-CPR retrain (the only mandatory retrain)

- Start a **new** run from scratch with `temp/fb_cpr_train.py`
  (`CorrectedFBcprAgent` is already the default path; do not resume `fbcpr_run1`
  and do not overwrite its directory — use e.g. `fbcpr_run2`).
- Change nothing else vs. the old run (same dataset, `seq_length=8`,
  `expert_asm_ratio=0.2`, `reg_coeff=1.0`, same FB hyperparameters) so the only
  difference in the comparison is the C1 discriminator fix.
- Expert episodes: either reuse the existing NAS cache (valid successful episodes)
  or, after the R7 fix, regenerate with `--regen-expert` for reproducibility.
  Decide once, record it in the run log.
- Watch the first ~1k updates: `disc_expert_loss`/`disc_train_loss` must not both
  saturate at ~0.00622 and `mean_disc_reward` must not pin at ~4.40. Confirm with
  the checkpoint smoke (observation-shuffle logit change ≫ the old 0.07).
- If this run ever needs resuming, pass `--initial-best-avg` **and** (after R2)
  `--initial-best-success-rate/-reward` from the previous run's log/config.
- **No FB retrain.** `fb_offline_ref/{best checkpoint,checkpoint}` remain the FB
  baseline exactly as Phase 2 measured them.

### 3. Latent-search reruns (Phase 5) — only the affected/superseded parts

- **Rerun:** single-z `reward`/`hold` cells affected by R1 (refs < 4 at slots=16;
  includes any run made with driver defaults). Use the fixed allocation (or
  `--ref-episodes 4` as a workaround until the fix lands).
- **Do not rerun for R1:** R5/hold-probe cells (refs=4), all seq LSO driver runs,
  align-objective rounds 1–4 (sequential scoring), and all eval rows. Note align
  rounds remain superseded *as decision evidence* by C6 — that is a protocol
  rerun (below), not a bug repair.
- **Run fresh under the corrected protocols for decision use:** `reward` cost if
  the metric is dense reward, C5-fixed `hold` cost if the metric is success;
  production/start latent always a candidate; held-out acceptance gate on disjoint
  seeds; reach reported only as Track P (baseline) / Track F (searches). Old
  hold-searched latents (pre-C5 predicate) must be re-searched before quoting.
- **Run on the new FB-CPR checkpoint** once step 2 finishes — latent numbers for
  CPR from `fbcpr_run1` describe near-plain-FB weights and cannot be reused.
- **Rescore only (cheap, optional):** single-z align columns (R5) and reach
  `task_cost`/`hold_cost` absolutes (R6) from stored latents in `search_best.npz`
  if those absolute numbers will be quoted. Rankings never depended on them.

### 4. Final comparison (Phase 6)

- Probe matrix with the success probe, no rendering on the measurement pass:
  FB existing (best/final) vs new FB-CPR (best/final and `success checkpoint`),
  40 episodes per lift task, success v2 primary, reward secondary, seeded resets,
  per-episode z. Render only named episodes afterwards (EGL rendering segfaults
  intermittently — see `AGENTS.md`).
- Update the latent-search README/REPORT tables with corrected numbers; mark old
  reach rows, the old FB-vs-CPR comparison, and reward-selected checkpoints as
  superseded. Drop the legacy z-only success column from probes/eval output now
  that the Phase 2 transition pass is done (C5 cleanup).
- Gate for the verdict: FB-vs-CPR stated on success v2 with the corrected CPR
  weights, or explicitly deferred until step 2 finishes.

### 5. Explicitly NOT required (separate projects if ever wanted)

- No FB retrain for any R-item or C2–C6 item.
- C4 Phase 2 (store `dynamic_goal_pos` per transition, recollect datasets, retrain
  FB **and** FB-CPR): optional exact-goal inference; do not bundle into step 2.
- Dense-reward redesign (gate `precision_reward` on grip/lift, shrink the
  unconditional grasp term): changes SB3 expert training, so it would require new
  SB3 collections and retrains; do not bundle into step 2.
- R8's TA/CMA-ES: fix the guards (cheap) or drop the options; no results depend on them.

### Standing reminders

- Do not quote old fixed-z reach numbers, the old FB-vs-CPR comparison, or
  reward-selected "best" as success-best.
- Do not adopt a latent because align is lower — held-out gate only.
- Keep `relabel_ratio == 1` enforced, or C1 silently returns.
- Do not `git add .` until R3 is fixed; commit selectively (note `temp/` drivers
  are intentional tracked code, `renders/` and chunk data are not).
- Do not edit a bash driver while bash is running it (`AGENTS.md`); extend by new file.
