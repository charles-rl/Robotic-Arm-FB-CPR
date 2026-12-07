# `src/latent_search` — latent (z) search for the SO-101 FB / FB-CPR checkpoints

Purpose: instead of getting the goal latent `z` from `model.reward_inference(...)` (the "reward search"
used by `src/fb_train.py` and `temp/fb_cpr_train.py` during training), **optimise `z` directly** so that
the frozen FB policy reproduces a *known-good expert trajectory* — the `best` episodes already cached at
`$NAS/data/expert/expert_<task>[_<pos>].npz`. Then compare the two on identical env episodes.

`$NAS = /mnt/idlab-nas/users/charles/robo-arm-fbcpr`.

> **2026-12-07 audit corrections (`temp/audit_fb.md`, C3/C5/C6) — read before quoting any table below.**
> The per-round tables that follow were produced under the old protocols and are **superseded** for
> decision-making: (C3) fixed-z reach rows are a Track-F fixed-z compromise over resampled goals, not
> production-comparable (the per-episode Track-P baseline is now reported separately by the single-z
> driver); (C5) lift success/`hold` below is the old z-only, xy-blind predicate — the canonical
> definition is now lifted >0.05 m **and** xyz distance to goal <0.05 m; (C6) `align` is no longer a
> decision objective (both drivers default to `--objective reward`, align needs
> `--allow-align-objective`, and adoption requires beating the start latent on held-out eval seeds).
> Historical tables are kept unchanged as the record of those rounds; corrected reruns are Phase 2/5/6
> work in the audit plan and had not been run when this note was added.

## Provenance (read-only extraction)

Everything under `vendor/` and `reference/` is a copy of a file from `~/crossembodiment`
(HEAD `f53eb7785a5dbc081e35ffce47e3024faed7dd55`, "Joint-angle objective weights, population recording,
ablation driver and video tools", Mon Nov 23 2026). The source repository was **not modified**
(`git status --porcelain` clean after the copy). Each copy is byte-identical to upstream **except a 3-line
analyzer preamble** (two pragma comments + one blank line) that keeps the repo-wide pyright/ruff gate from
firing on upstream's humanoid code. Verify any file with

```bash
diff <(tail -n +4 src/latent_search/vendor/crossembodiment/optim.py) ~/crossembodiment/crossembodiment/optim.py
```

`PROVENANCE.sha` lists the upstream sha256, the local sha256 and the path for all 10 files. Line counts in
the table below include the 3 preamble lines. The upstream project is a *different* embodiment (humanoid
Motivo M-1, 256-d latent, SMPL motion clips); what transfers is the **search machinery**, not the humanoid
cost terms.

| copied file | lines | what it is | used by the SO-101 adapter? |
| --- | --- | --- | --- |
| `vendor/crossembodiment/optim.py` | 309 | `Adam`, `ES` (antithetic/independent, rank/raw fitness, optional subspace, save/resume), `CEM`, `CMAES`, `RandomSearch`, `LSO`, `TrajectoryAdaptation`, `single_latent_optimizer()`, `colored_noise`, `return_to_go` | **yes** — the optimisers |
| `vendor/crossembodiment/search.py` | 144 | `SearchLoop` (one latent) and `SequenceSearchLoop` (a latent per step) orchestration around an optimiser + scorer | **yes** — the generation loop |
| `vendor/crossembodiment/geometry.py` | 155 | `project_z` (metamotivo `|z| = sqrt(dim)` projection), `unit_sphere`, `sphere16`, `ang_pair`, `rank_normalize`, quaternion/heading helpers | **yes** — `project_z`, `ang_pair` (via the loops) |
| `vendor/crossembodiment/records.py` | 128 | `RunRecorder`: `best_z.npy`, `z_trace.npz`, `curve.csv`, `summary.json`, `eval.csv`, `state.npz` | **yes** — output layout |
| `vendor/crossembodiment/costs.py` | 587 | cost-term composition: `ScoreContext`, `CompositeCost`, `AsType`, `BFMSimilarity`, `Anchor`, plus humanoid terms | partially — `BFMSimilarity` is the same cost we use; `Heading`/`IKResidual`/`DTW`/`PHCReward` are humanoid-only reference |
| `vendor/crossembodiment/rollout.py` | 137 | `BatchRollout`: N slots rolled in lockstep with one latent per slot, same-seed (= same start state) so the only difference between slots is `z` | pattern reference — the SO-101 env is not a gym vector env, so `so101_latent_search.py` has its own `rollout_slots` |
| `vendor/model/bfm_align.py` | 91 | `obs_from_qpos`, `embed` (= `model.backward_map`), `cos_per_frame`, `bfm_align_loss = 1 - mean_t cos(B(o_t), B(g_t))`, `batch_bfm_align` | **yes** — the cost core (its `obs_from_qpos` step-5 qpos→obs reconstruction is *not* needed here: our expert files already hold the 65-dim FB observations) |
| `reference/single_z_search.py` | 378 | the upstream driver: `--algo es/cem/cmaes/random`, `--pairs 8 --sigma 0.25 --lr 0.5`, `--eval-every`, `--anchor-weight`, objectives `align/phys/both/bfm/mse/dtw/phc`, writes `best_z.npy` + `curve.csv` + `summary.json` + `z_trace.npz` | reference only (imports `crossembodiment.*`, humanoid MuJoCo sim) |
| `reference/lso_search.py` | 126 | upstream latent-**sequence** search driver (BFMTrack-style LSO / TA, per-step z) | reference only |
| `reference/infer_z_from_qpos.py` | 126 | upstream baselines: `model.tracking_inference` / `goal_inference` on a clip, cosine curve of the searched z vs those | reference only — the same two baselines are implemented in the adapter |

`vendor/crossembodiment/paths.py`, `problems.py`, `sim.py`, `obs.py`, `policy.py` were **not** copied: they
encode the humanoid repo's asset paths, its SMPL/hip-pitch cost terms, its `humenv` wrapper and its Motivo
checkpoint constant. The adapter instead has its own FB model wrapper (three methods, same shape as
`policy.py:14-38`: `latents` / `act` / `embed`).

## How the method maps onto this repo

| upstream (crossembodiment) | here (SO-101 FB) |
| --- | --- |
| frozen policy = Motivo M-1, `z_dim 256`, `\|z\| = 16` | our `FBAgent` / `FBcprAgent`, `z_dim 100`, `\|z\| = sqrt(100) = 10` (`norm_z: True`, `model.project_z`) |
| reference = human motion clip → `obs_from_qpos` (qpos/qvel → 374-dim obs, step 5) | reference = expert episode, `observations` column is **already** the 65-dim `fb_obs` |
| rollout = `humenv` env + `policy.act(obs, z/sqrt(256))` | `SO101LiftEnv` / `SO101ReachEnv` (`fb_train=True`, `evaluate=True`, `delta_end_effector`), `agent._model.act(obs, z, mean=False)` |
| cost = `1 - mean_t cos(B(rollout_t), B(clip_t))` | identical: `B` = our `model.backward_map` on the 65-dim state |
| start state: clip's frame 0 | the expert episode's frame 0 **restored into MuJoCo** from the `physics` column (`environment.py:247` = `qpos` ‖ `qvel`, 38 numbers) so every candidate starts where the expert started |
| CRN: all slots share the same seed → same start state | same, and stronger: the state is *set*, not seeded |

Two things that do **not** carry over and why:

- Upstream `z` is a fixed clip latent from `data/origin_z`. Here the analogous starting latents are the
  z's the model itself infers for that expert episode: `goal_inference(last obs)`,
  `tracking_inference(obs sequence)`, `reward_inference(...)` (the current method), and for FB-CPR
  `encode_expert(obs sequence)`. The search starts from `goal_inference` (or `--start random|zero`).
- `dynamic_goal_pos` (the lift/reach goal) is **not** in the 65-dim FB observation
  (`environment.py:169-172`: 29 robot + 18 cube A + 18 cube B), so the align cost is goal-blind; the goal
  only matters for the *dense-reward* evaluation, where it is set exactly as `reset()` sets it.

## Layout

```
src/latent_search/
  README.md                 this file (method, provenance, per-round result sections, gotchas)
  REPORT.md                 the short report: main table, top cells, did z_0 from reward_inference help,
                            the two measurement facts (baseline variance, align saturation) and what to use
  PROVENANCE.sha            upstream + local sha256 of the 10 copied files
  vendor/crossembodiment/   optim.py search.py geometry.py records.py costs.py rollout.py
  vendor/model/bfm_align.py
  reference/                single_z_search.py lso_search.py infer_z_from_qpos.py
  so101_latent_search.py    SINGLE-z driver: expert reference -> latent search -> env eval vs baselines
                            (the z baselines — reward / goal / trajmean / random — live in `baseline_zs()`
                             and `RewardSearch` in this file; there is no separate baselines.py)
  so101_seq_search.py       SEQUENCE driver: one latent per control step (BFM-Track's LSO), same objective,
                            same restored expert start states and the same eval protocol; re-evaluates the
                            single-z latents on the identical eval episodes so seq-vs-single is paired
```

Static analysis: `pyrightconfig.json` excludes `src/latent_search/vendor` and `src/latent_search/reference`,
because those files are upstream's verbatim copies (their `crossembodiment.*` imports do not exist here) and
must not be "fixed" locally.

## Run

Everything runs with **CWD `src/`** (flat imports: the driver does `from environment import ...`, and it
imports the vendored modules as `latent_search.vendor...`).

```bash
cd ~/Robotic-Arm-FB-CPR/src
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 \
  ../.venv/bin/python latent_search/so101_latent_search.py --task lift_center \
    --ckpt /mnt/idlab-nas/users/charles/robo-arm-fbcpr/checkpoints/fb_offline_ref/"best checkpoint" \
    --algo es --gens 40 --slots 16 --out ../logs/latent_search/<name>
```

The batch sweep over the 4 checkpoints x 6 tasks is driven by `temp/latent_search_sweep.sh` (repo rule:
one-off drivers live in `temp/`, not `src/`).

## Latent sequence search — `so101_seq_search.py` (one z per timestep)

The single-z search gives the policy **one** goal vector for a whole episode, which is why a searched z can
score align 0.05 and still fail the task: a single z cannot encode a *motion*. The sequence version copies
BFM-Track's LSO (Rupf et al. 2026) from the same vendored code (`vendor/crossembodiment/optim.py:247 LSO`,
`vendor/crossembodiment/search.py:95 SequenceSearchLoop`, reference CLI `reference/lso_search.py`):

```
mu_t  (S, z_dim) on the unit sphere, one latent per control step t = 0..S-1
z_t^n = unit(mu_t + sigma * eps_t^n),  eps = 1/f^beta pink noise ALONG TIME (correlated across t)
r_t^n = cos(B(s_{t+1}^n), B(g_{t+1}))                     per-step similarity, padded steps score 0
R_t^n = sum_{j>=t} gamma^(j-t) r_j                        each latent credited only with what follows it
A_t^n = R_t^n - mean_{i!=n} R_t^i                         leave-one-out baseline
mu_t  = unit(mu_t + Adam(mean_n A_t^n eps_t^n / sigma))   Adam on the sphere
```

What was re-pointed, and what is upstream's number kept verbatim:

| item | BFM-Track / upstream | here |
| --- | --- | --- |
| latent dim | 256 (M-1) | `archi.z_dim` = 100 |
| `LSO.ask()` noise shape | hard-coded `(n, 256, S)` | `class LSOGeneric(LSO)` overrides **only** `ask()` to follow `mu.shape`; the vendored file stays byte-identical |
| latent radius fed to the actor | `z_scale = 16` (= sqrt(256)) | `sqrt(z_dim)` = 10, which is metamotivo's own `project_z` radius |
| start `mu` | `unit(B(g_{t+1}))` | same (`--start mu`); `--start track` gives Motivo's zero-shot window-8 tracking latent, `--start random` the sphere |
| defaults | n 128, iters 24, sigma 0.0125, lr 0.00625, beta 1, gamma 0.97 | iters/sigma/lr/beta/gamma verbatim; **n 32** — affordable only because every candidate's actor call is batched across the population (one forward pass per timestep instead of n per timestep, the `BatchRollout` idea in `vendor/crossembodiment/rollout.py`): measured 792 rollouts x 2 references x 60 steps in **82 s batched** vs ~90 s for *one* 36-rollout generation when each rollout stepped the GPU separately (5x at n=8, and the unbatched version needed ~37 min/task) |
| cost | `1 - sum_t r_t / S` | same, averaged over the 2 reference episodes |

The batched and unbatched scorers agree to the printed precision (start cost 0.2744 identical, `track` and all
four single-z rows identical) — a batched matmul is not bit-identical to a per-row matmul, and the lift env is
chaotic enough to amplify 1e-7 into visible reward differences, so treat ~1 % jitter on a single cell as noise.

**Cost inside the search vs re-scored (measured, lift_center).** The cost `LSO` optimizes is measured with the
whole population in flight (33 batched actor rows per timestep); the align column in `eval.csv` re-scores the same
sequence alone (1 row per call). A batched matmul is not bit-identical to a per-row matmul, and the lift env
amplifies that 1e-7 through cube contact into O(1) state differences within ~20 steps, so the two numbers differ
by ~0.05-0.10 in *both* directions:

| checkpoint | start | best inside the search | same z re-scored alone |
| --- | --- | --- | --- |
| fb_best | 0.4887 | 0.2594 | 0.2317 |
| fb_latest | 0.4861 | 0.2432 | 0.3378 |
| fbcpr_best | 0.5697 | 0.3537 | 0.3285 |
| fbcpr_latest | 0.5751 | 0.3941 | 0.4784 |

Consequence: inside one `curve.csv`, differences below ~0.1 are noise, so `best_it` should not be read as a clean
convergence point. Across methods the comparison is still apples-to-apples because every align number in the table
is re-scored the same way (n = 1), and the headline comparison uses the dense eval reward on the standard seeded
protocol, which never reuses a search-time env.

Two deviations from the single-z run worth knowing when reading the numbers: the horizon is the first
`--seq-steps 60` steps of the episode and the **last latent is held** for the remaining steps (upstream also
controls a fixed window), and the sequence is scored per step, so an early termination costs the remaining
steps' similarity instead of being masked out.

```bash
cd ~/Robotic-Arm-FB-CPR/src
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  ../.venv/bin/python latent_search/so101_seq_search.py \
    --ckpt ../logs/latent_search/ckpt_snapshot/fb_best --algo lso --n 32 --iters 24 --seq-steps 60
```

Sweep driver `temp/latent_seq_sweep.sh` (phase 1 upstream sigma/lr, phase 2 4x noise), plus
`temp/latent_seq_phase.sh <tag> <n> <iters> <refs>` for one phase (used for the long and refs4 phases) and
`temp/latent_seq_more.sh` to run those two back to back. Tables/figures: `temp/aggregate_latent_seq.py \
--roots <dir> [--roots <dir> ...]` — pass `--out renders/x.png` with the extension, and note that
`so101_seq_search.py --tasks` takes explicit task names (there is no `all` sentinel; `--tasks all` looks for
`expert_all.npz` and dies in five seconds).

## Expert replay fidelity (measured — the lift case needed two fixes)

`--selftest` restores an expert episode's frame 0 and replays its stored actions, comparing the result with
the stored observations. Getting lift to reproduce took two fixes, both in `restore_episode_start` /
`make_eval_env`:

1. **Do not trust the `physics` column for lift.** `_get_robot_state` (`src/environment.py:140-167`) puts
   `data.cvel[gripper_body_id]` in `obs[21:26]`, and cvel is a pure function of (qpos, qvel) — yet in the lift
   expert files `physics[0]` and `observations[0]` come from *different simulation instants*: restored bit-for-bit
   (`max|dqpos| = max|dqvel| = 0`), the state reproduces `obs[0:21]` to 1e-7 and misses `obs[21:26]` by 3.6e-02
   (gripper cvel, e.g. -2.0528 vs -2.0167). Cause: `temp/fb_cpr_train.py:173-184` calls
   `env.seed(seed + attempts)` **after** `env.reset()`, which re-resets the env, so the stored frame-0 obs and the
   stored frame-0 physics come from two different resets.
2. **Pin the env to the episode's own `cube_focus_idx`.** With `forced_cube_pos_idx` the forced slot goes to the
   *target* cube, so focus 0 and focus 1 mirror the layout. Measured over 40 seeds with focus 0 there are exactly
   4 cube layouts: cube A always at rel (0.20, -0.00, 0.012) and cube B at (0.20, ±0.15) or (0.35, ±0.10); a
   focus-1 episode has them swapped and is unreachable from a focus-0 env (residual 1.5e-01).

`select_start_mode` tries both reconstructions and keeps the one that reproduces `observations[0]` (tolerance
1e-3; `--start-from auto|physics|reset`), and `run_task` builds each search slot with its reference's focus while
keeping a separate focus-0 env for the dense-reward evaluation. Probes: `temp/probe_restore.py`
(per-step growth, diverging obs block), `temp/probe_restore2.py` (restored vs stored state, which dims),
`temp/probe_restore3.py` (the physics-vs-obs instant mismatch, and reset-mode residuals).

| task | mode chosen | frame-0 residual | replayed 60 steps, max abs obs error |
| --- | --- | --- | --- |
| lift_center, lift_left (3 episodes each; focus 0 and 1) | `reset`/seed 0 or 1 | 1.04e-07 | 2.0e-07 … 2.3e-07 |
| reach (3 episodes) | `physics` | 8.65e-08 | 8.1e-07, 6.3e-06, 2.1e-06 |

So every reference frame — and hence the whole backward-map reference sequence — is the exact state sequence the
collector recorded, and every candidate z is rolled out from the identical start state (common random numbers):
the align cost isolates the effect of `z` alone. Reach is the opposite case — its collector env randomised cube
placement, so the `physics` column *is* the record and `reset` cannot reproduce it.

The dense-reward eval does **not** replay the expert start state: it uses ordinary `reset(seed=1000+ep)` episodes
on a `forced_cube_focus_idx=0` env, exactly the `Workspace.eval` protocol, so those numbers stay comparable to the
runs' own wandb evals and to `temp/success_probe.py`.

## Objective definition and reproducibility (measured)

Three things had to be pinned down before a searched cost means anything. Probes: `temp/probe_align_repro.py`
(determinism, env equivalence, effect of the re-sampled goal) and `temp/probe_align_chaos.py` (repeatability,
sensitivity to perturbation size, cuda vs cpu). Run on `fb_best`, task `reach`, 2 reference episodes:

- **Rollouts are bit-reproducible.** Same env + same z, three times → identical observations (`max|diff|
  0.000e+00`, cost 0.241454 every time); four independently constructed slot envs give identical rollouts. The
  `dynamic_goal_pos` re-sampled at every restore (the expert files do not store the goal) never enters the 65-dim
  `fb_obs`, so it cannot move the cost.
- **The cost is flat in z below ~1e-2.** Perturbing z along a fixed random direction by d = 1e-9 … 1e-1 moved the
  mean cost only from 0.569069 to 0.569085 (d = 1e-2 → 0.568512). There is no local gradient to follow at that
  scale, which is why the search step size matters: `--sigma 0.25` gives ‖σ·ε‖ ≈ 0.25·√100 = 2.5 on the
  radius-√100 = 10 sphere, roughly a 14° angle per candidate — the regime where the cost does move (a random z
  costs ≈0.5, the mean-B-of-trajectory z ≈0.08).
- **cuda and cpu agree to 6e-5** on the same z (0.443471 vs 0.443532), far below the spread across reference
  episodes.
- **Every candidate is scored against *every* reference and the costs are averaged.** The same z costs 0.4435 on
  reach ep0 and 0.6947 on ep1; scoring candidates round-robin over references (one rollout each, what the first
  version did) silently ranks them against different targets — it reported a best of 0.058 for a latent that
  scored 0.197 when re-measured on the other reference. `AlignProblem.score` now returns the mean over references,
  so `start_cost`, the search's best cost and the per-method `align_cost` in `summary.json` are one and the same
  quantity, and `--slots` sizes the *candidate* count while `slots × len(refs)` env instances are built.

Contract gotcha when reusing the vendored loop: `single_latent_optimizer` and `SearchLoop` must be handed a **1-D**
z. `SearchLoop.step` calls `copies(self.z, n)` and `ang_pair(z_prev, self.z)` and `ES.tell` keeps whatever shape it
was given, so a `(1, z_dim)` start makes `ang_pair` do `(1,100) @ (1,100)` →
`ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0 … size 1 is different from 100`.
`SearchLoop(n_slots=…)` is a different thing: it only sizes the extra mean-z rollout.

## Results (2026-12-06): latent search vs the reward-search baseline

Full sweep: 4 checkpoint copies (`fb_best`, `fb_latest`, `fbcpr_best`, `fbcpr_latest` from
`$NAS/checkpoints/{fb_offline_ref,fbcpr_run1}/{best checkpoint,checkpoint}`) x 6 tasks
(reach + lift center/left/right/farleft/farright) x 2 phases (ES, then the random control).
Dense **unscaled** eval reward, 10 episodes, identical seeds (1000+) for every method, so the rows are paired.
Text tables: `logs/latent_search/table_es.txt`, `logs/latent_search/table_es_random.txt`.

Mean eval-reward delta, searched z minus `reward_inference` (positive = the latent search wins):

| checkpoint | ES (start z = goal_inference) | random control | align cost: start -> best (ES) |
| --- | --- | --- | --- |
| `fb_best` | **-46.1** (2/6 wins) | -25.2 | 0.228 -> 0.107 |
| `fb_latest` | **+1.3** (4/6) | -63.6 | 0.149 -> 0.086 |
| `fbcpr_best` | **+72.6** (6/6) | +77.9 | 0.453 -> 0.238 |
| `fbcpr_latest` | **+77.9** (6/6) | +96.1 | 0.427 -> 0.239 |

Absolute numbers (ES phase, six-task mean of the paired 10-episode eval, verified by re-reading every
`eval.csv`): reward search **162.2 / 141.2 / 62.8 / 65.6** (fb_best / fb_latest / fbcpr_best / fbcpr_latest),
searched z **116.1 / 142.4 / 135.4 / 143.5**, population-mean z **143.2 / 119.5 / 152.8 / 157.4**, `goal_inference`
89.1 / 111.6 / 76.9 / 85.9, encode-expert-style `trajmean` 98.1 / 85.6 / 131.2 / 137.7, random z 14.5 / 14.3 /
23.5 / 23.5. Biggest cells: `fbcpr_latest` lift_far_right 46.9 -> **192.6**, lift_right 44.5 -> **182.4**;
`fbcpr_best` lift_far_right 46.1 -> **191.2**. Worst: `fb_best` lift_far_left 249.1 -> 98.9.

Those six-task means are reproducible across processes: `so101_seq_search.py` re-evaluates the same single-z
latents in a separate run and lands within 0.3 of every number above (the `single_*` columns of
`logs/latent_search/table_search_seq.csv`), so differences of that size in a single cell are noise.

What the sweep actually says:

1. **The align cost falls in all 24 cells** (the search does its job on its own objective) — see
   `renders/latent_curves_es.png`; most of the descent happens in the first ~10 generations of 40, and 40
   generations x 16 candidates x 2 references cost ~130 s of env time per task.
2. **Dense reward only follows on the FB-CPR checkpoints**, whose `reward_inference` z is far from the expert
   (align 0.40-0.67, ~55 reward). There, any z near the expert trajectory recovers most of the expert behaviour.
3. **On FB the objective over-shoots.** `fb_best`'s reward z is already at align 0.10-0.30; pushing it to 0.05
   optimizes something the dense reward does not pay for, and 4/6 cells regress. The control makes this sharp:
   plain **random** search reaches an even *lower* align cost on `fb_best`/`fb_latest` (0.076 / 0.075) and also
   loses reward. Lower align cost is not a proxy for higher reward once the z is already close.
4. **ES is not what earns the FB-CPR win** — the random control with the same 1280-rollout budget does as well
   or better (+77.9 / +96.1). The gain comes from optimizing the backward-map alignment objective at all, not
   from the ES gradient estimate. (Upstream LOES needed ES because its objective is a noisy physical-tracking
   cost; here the cost is cheap and repeatable, so any search direction works.)
5. **The population-mean z frequently beats the best z** (`fb_best` lift_center 152 vs 58, `fbcpr_latest`
   lift_far_left 185 vs 127, `fbcpr_best` lift_center 163 vs 103). Averaging the searched latents over
   generations is a free improvement and is reported as `search_mean_z` in every `eval.csv`.
6. Reference choice matters for single-reference statements: on `fb_best` lift_center the *shown* reference
   episode scores goal 0.162 vs searched 0.257, while the 2-reference mean the search optimizes is goal 0.290
   vs searched 0.243. Cost comparisons are only meaningful on the same reference set and horizon.

Caveats: 10 eval episodes per cell (sem bars in the figures are wide, several deltas are within noise), the
align objective uses the 2 longest expert episodes truncated to 60 frames, and lift success by the env
predicates is ~0 for every method at this training stage (the dense reward is the signal to read).

## Results (2026-12-06): the latent SEQUENCE search vs the single-z search

Same 4 checkpoints x 6 tasks, same 10 paired eval episodes, same expert references (2 episodes, 60 scored steps),
but the decision variable is now a whole `(60, 100)` latent sequence optimized by `LSO` instead of one z.
Per-method six-task means of the dense eval reward (`logs/latent_search/table_search_seq*.csv`; figures
`renders/latent_seq_comparison_search_seq*.png`):

| phase | checkpoint | goal | track (zero search) | reward search | single-z ES | ES mean-z | **seq LSO** | random seq |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| upstream sigma .0125 | `fb_best` | 89.1 | 117.2 | **162.2** | 116.1 | 143.3 | 94.3 | 25.1 |
| upstream | `fb_latest` | 111.6 | 93.8 | 141.2 | 142.4 | 119.5 | 95.6 | 25.8 |
| upstream | `fbcpr_best` | 76.9 | 89.2 | 62.8 | 135.4 | 152.8 | **133.3** | 23.9 |
| upstream | `fbcpr_latest` | 85.9 | 87.8 | 65.6 | 143.5 | 157.4 | **112.6** | 23.9 |
| wide sigma .05 / lr .01 | `fb_best` | 89.1 | 117.2 | **162.2** | 116.1 | 143.3 | 123.4 | 25.1 |
| wide | `fb_latest` | 111.6 | 93.8 | 141.2 | 142.4 | 119.5 | 107.3 | 25.8 |
| wide | `fbcpr_best` | 76.9 | 89.2 | 62.8 | 135.4 | 152.8 | 93.8 | 23.9 |
| wide | `fbcpr_latest` | 85.9 | 87.8 | 65.6 | 143.5 | 157.4 | **150.0** | 23.9 |
| long n16 x 64 iters | `fb_best` | 89.1 | 117.2 | **162.2** | 116.1 | 143.3 | 105.3 | 25.1 |
| long | `fb_latest` | 111.6 | 93.8 | 141.2 | 142.4 | 119.5 | 73.9 | 25.8 |
| long | `fbcpr_best` | 76.9 | 89.2 | 62.8 | 135.4 | 152.8 | 98.3 | 23.9 |
| long | `fbcpr_latest` | 85.9 | 87.8 | 65.6 | 143.5 | 157.4 | 109.9 | 23.9 |
| refs4 (4 references) | `fb_best` | 89.1 | 117.2 | **162.2** | 116.1 | 143.3 | 100.1 | 25.1 |
| refs4 | `fb_latest` | 111.6 | 93.8 | 141.2 | 142.4 | 119.5 | 94.5 | 25.8 |
| refs4 | `fbcpr_best` | 76.9 | 89.2 | 62.8 | 135.4 | 152.8 | 115.6 | 23.9 |
| refs4 | `fbcpr_latest` | 85.9 | 87.8 | 65.6 | 143.5 | 157.4 | **129.6** | 23.9 |

Head-to-head for the searched sequence (`seq_best`), mean over the six tasks:

| phase | checkpoint | vs `reward_inference` | wins | align cost delta | vs single-z ES |
| --- | --- | --- | --- | --- | --- |
| upstream | `fb_best` | **-67.9** | 1/6 | -0.101 | -21.8 |
| upstream | `fb_latest` | **-45.6** | 1/6 | -0.160 | -46.9 |
| upstream | `fbcpr_best` | **+70.5** | 6/6 | -0.128 | -2.1 |
| upstream | `fbcpr_latest` | **+47.0** | 6/6 | -0.102 | -30.9 |
| wide | `fb_best` | -38.7 | 2/6 | -0.071 | +7.4 |
| wide | `fb_latest` | -33.9 | 3/6 | -0.185 | -35.2 |
| wide | `fbcpr_best` | +31.0 | 5/6 | -0.124 | -41.6 |
| wide | `fbcpr_latest` | +84.5 | 5/6 | -0.174 | +6.5 |
| long | `fb_best` | -56.8 | 1/6 | -0.136 | -10.7 |
| long | `fb_latest` | -67.3 | 1/6 | -0.174 | -68.5 |
| long | `fbcpr_best` | +35.5 | 6/6 | -0.140 | -37.1 |
| long | `fbcpr_latest` | +44.4 | 5/6 | -0.116 | -33.6 |
| refs4 | `fb_best` | -62.1 | 1/6 | -0.038 | -16.0 |
| refs4 | `fb_latest` | -46.7 | 2/6 | -0.094 | -48.0 |
| refs4 | `fbcpr_best` | +52.8 | 6/6 | -0.114 | -19.8 |
| refs4 | `fbcpr_latest` | +64.0 | 6/6 | -0.102 | -13.9 |

What it says:

1. **Per-step latents help exactly where the checkpoint's own latent is bad.** On the FB-CPR copies the sequence
   search lifts 62.8 / 65.6 to 133.3 / 112.6 (6/6 and 6/6 task wins vs `reward_inference`) because their
   `reward_inference` z sits at align 0.40-0.69; the single-z search gets essentially the same reward there
   (135.4 / 143.5), so the extra 5900 parameters buy nothing once the latent is free to move.
2. **On the FB checkpoints it is actively worse than a single z** (-67.9 / -45.6), even though the align cost
   still falls (-0.101 / -0.160). Same failure mode as finding 3 of the single-z section above, amplified: a
   time-varying latent can chase the reference frame-by-frame while the dense reward (which pays for holding the
   cube up at the end) decays. `fb_best` lift_left is the clearest case: single-z reward 213.0 -> sequence 92.8.
3. **More optimisation lowers the cost and does not buy reward.** `search_seq_long` (n 16 x **64** iterations,
   1088 rollouts, 105-119 s/task) reaches the lowest costs of any setting (`fb_latest` lift_center 0.0414,
   `fb_best` 0.2413) and the biggest align improvement (-0.136 / -0.174), yet its reward is the worst of the four
   settings on the FB copies (105.3 / 73.9). `search_seq_refs4` (4 reference episodes instead of 2, so each
   candidate is scored on twice the evidence) moves the other way: smaller align gains (-0.038 / -0.094) but the
   most stable FB-CPR result (+52.8 / +64.0, 6/6 wins each, `fbcpr_latest` 129.6 against 112.6 upstream). Wider
   steps (sigma 0.05 / lr 0.01) help 3 of 4 checkpoints at the 24-iteration budget (+29 on `fb_best`, +37 on
   `fbcpr_latest`, -40 on `fbcpr_best`). That asymmetry - cheaper target, better cost, worse behaviour - is the
   signature of fitting the reference instead of the task.
4. **The zero-search per-step latent (`track`, Motivo's window-mean backward map of the reference) is the best
   cheap option on several cells** - `fb_best` lift_left 209.0, `fbcpr_best` lift_center 134.8, and a six-task
   mean of 117.2 on `fb_best` against 94.3 for the searched sequence. If the goal is a usable z schedule rather
   than a study of search, compute this one.
5. The sequence population mean (`seq_mu`) tracks `seq_best` closely on the six-task means (84.1 vs 94.3 on
   `fb_best`, 123.6 vs 133.3 on `fbcpr_best`, 112.1 vs 112.6 on `fbcpr_latest`) and is **better** than the best
   sample in the long phase on both FB-CPR copies (118.2 vs 98.3, 114.8 vs 109.9) and in refs4 (123.6 vs 115.6,
   131.2 vs 129.6), so taking `z_mu` rather than the winner is the more robust read here.

Costs: one task = 33 candidates x 24 iterations x 2 references x 60 steps = 79 200 env steps in ~80 s with the
batched actor, plus ~35 s for the eight paired eval episodes; a full 6-task checkpoint is ~11 min. The long phase
(1088 rollouts) costs ~110 s/task and refs4 (792 rollouts x 4 references) ~150 s/task.

Best sequence setting per checkpoint over the four tried: `fb_best` wide 123.4, `fb_latest` wide 107.3,
`fbcpr_best` upstream 133.3, `fbcpr_latest` wide 150.0 — none of them beats the **single-z** search's
116.1 / 142.4 / 135.4 / 143.5 by more than ~7, and all of them lose to it on `fb_latest`.

## Results (2026-12-06, round 2): both searches re-run on the *current* checkpoints (`ckpt_v2`)

The two training runs kept going, so the whole comparison was repeated on fresh snapshots: `fb_best` (the run's
best-so-far as of 10:35 UTC), `fb_latest` (≈ **2.26 M** updates, resumed at 1.2 M), `fbcpr_best` (best-so-far as of
10:32), `fbcpr_latest` (≈ **0.94 M** updates). A checkpoint carries no step field, so "best" is dated, not counted.
Same protocol as above: 6 tasks, 10 paired eval episodes (seed 1000), 2 expert references x 60 scored steps, ES with
`--pairs 8 --slots 16 --gens 40`, LSO with `--n 32 --iters 24`. Six-task mean dense eval reward:

| checkpoint | `goal` | `trajmean` | **`reward_inference`** | single-z ES | ES mean-z | seq LSO best | **seq LSO `mu`** | `track` (no search) | random z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fb_best` | 93.8 | 70.6 | **164.6** | 114.4 | 92.7 | 76.2 | 84.8 | 85.6 | 22.5 |
| `fb_latest` | 129.1 | 96.4 | **199.8** | 96.0 | 92.4 | 107.3 | 81.7 | 92.4 | 20.4 |
| `fbcpr_best` | 144.6 | 137.5 | 141.1 | 168.8 | 169.9 | 162.7 | **204.8** | 130.4 | 43.7 |
| `fbcpr_latest` | 128.0 | 126.2 | 112.2 | **233.1** | 126.9 | 146.6 | 140.6 | 166.7 | 24.0 |

Task wins out of 6 for the searched latent vs `reward_inference`: single-z ES 2/1/3/4, sequence 0/1/4/4,
`track` 0/0/3/6. Mean deltas: ES **-50.2 / -103.8 / +27.7 / +120.9**, sequence **-88.4 / -92.5 / +21.6 / +34.4**,
`track` -79.0 / -107.4 / -10.7 / **+54.5**.

Round 1 vs round 2 for the same method — the policies themselves moved a lot:

| checkpoint | reward-search mean (v1 → v2) | best align the search reached (v1 → v2) |
| --- | --- | --- |
| `fb_best` | 162.2 → 164.6 | 0.048 → 0.015 |
| `fb_latest` | 141.2 → **199.8** (success 0.12) | 0.041 → 0.016 |
| `fbcpr_best` | 62.8 → **141.1** | 0.048 → 0.046 |
| `fbcpr_latest` | 65.6 → 112.2 | 0.077 → 0.017 |

What round 2 adds to the conclusions:

1. **The align metric saturates near zero, and then it is useless as a ranking.** In `fb_latest/lift_left` the
   reward-search z scores align **0.020 → 423.0 (40 % success)** while the searched z scores align **0.031 →
   65.6**; in `fb_best/lift_left` align 0.119 → 312.6 versus 0.032 → 47.3. Two latents that the cost calls equally
   close to the expert differ **6x** in return. Once the checkpoint can follow a z at all, "closer to the expert
   frames" stops ordering candidates, so the search optimizes inside a flat region and picks essentially at random
   among near-zero-cost z's.
2. **The FB-CPR win is now large and real.** `fbcpr_latest` lift_far_left 163.5 → **460.5**, lift_left 154.7 →
   **367.1**, lift_right 28.3 → **229.7** (align 0.40-0.57 → 0.02-0.08), and `fbcpr_best` lift_center with the LSO
   population mean reaches **581.8 with 60 % success** — the best single cell in the whole study. Reward inference
   on a CPR checkpoint is still the weak link, not the search.
3. **Per-step latents are still a wash against a single z** (4 of 8 checkpoint-means better, none by more than
   +11.3), but the LSO **population mean** (`z_mu`, not the best sample) is now the best sequence artifact on
   `fbcpr_best` (204.8, 6/13/0.13-style stability across cells) and beats its own best sample there by +42.1.
4. **`track` is the cheapest winner for `fbcpr_latest`** — 6/6 task wins over reward inference, mean +54.5, with no
   rollouts at all (it is just the window-8 mean of the reference's backward-map embeddings). If you need a z
   schedule from a CPR checkpoint today, use this before running any search.
5. Random z is still ~20-44, so all of these methods are far above the null; and `mean B of traj` (FB-CPR
   `encode_expert`) now tracks `goal` closely (70.6-137.5), i.e. the CPR encoder is no longer the broken thing it
   looked like at 487 k updates.

Reproduce: `bash temp/latent_v2_snapshot.sh` (copies the live NAS checkpoint dirs twice and compares, because the
trainers rewrite them in place), then `bash temp/latent_v2_search.sh` (writes `logs/latent_search/v2_single` and
`v2_seq`, ~26 min wall for 4 checkpoints x 6 tasks x 2 phases on GPU 1), then
`temp/aggregate_latent_search.py --roots logs/latent_search/v2_single` /
`temp/aggregate_latent_seq.py --roots logs/latent_search/v2_seq`.

Gotcha found while doing this: `so101_seq_search.py --single-phase` expects a phase **name** next to the other
phases. Passing a path (`../logs/latent_search/v2_single`) joined onto the checkpoint's grandparent directory and
produced a doubled component (`logs/latent_search/../logs/...` -> `logs/logs/...`), so **all 24 `v2_seq` cells
silently lost their tiled single-z comparison rows** — `load_single_z` returned `{}` with no message. Fixed: both
spellings are now tried and a miss prints `!! no single-z result for ...`. The v2 sequence table above is therefore
compared against the single-z run's own rows, which is valid because the eval protocol (env, 10 episodes, seed
1000) is identical across the two runs and reproduces to ±0.3.

## Results (2026-12-06, round 4 — HEADLINE): the same `ckpt_v3` weights, but the search starts from *your* z

Round 3 always initialised the search from the reference (`goal` for the single-z ES, `B(g_{t+1})` per step for LSO),
which **throws the production latent away** — `reward_inference` never influenced the search at all. Round 4 changes
only `z_0`: `--start reward` (single-z, `z_0 = project_z(Σ r·B)`, radius 10) and `--start rewardz` (sequence,
`mu0[t] = unit(reward z)` tiled over the 60 steps). Weights, tasks, hyperparameters, references and eval episodes are
identical to round 3, so the two rounds differ in nothing but the starting latent.

Six-task mean dense eval reward (10 paired episodes, seed 1000; `ckpt_v3` weights in both):

| checkpoint | `REWARD` (your method) | single-z search | search pop-mean | **sequence best** | **sequence pop-mean** | goal-init single (r3) | goal-init sequence (r3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fb_best` | 184.2 | 97.4 | 89.0 | **175.2** | 161.5 | 114.4 | 76.2 |
| `fb_latest` | 147.8 | 81.2 | 84.3 | **133.9** | 144.2 | 108.5 | 113.1 |
| `fbcpr_best` | 264.6 | 273.7 | 146.0 | 237.9 | **265.3** | 297.8 | 148.4 |
| `fbcpr_latest` | 281.9 | 223.8 | 228.6 | 230.6 | **291.6** | 217.7 | 127.8 |

Deltas vs `REWARD` on the same episodes: single-z **−86.8 / −66.6 / +9.1 / −58.1**; sequence best **−9.0 / −13.9 /
−26.7 / −51.3** (4/6, 3/6, 3/6, 3/6 task wins); sequence pop-mean **−22.7 / −3.6 / +0.7 / +9.7**.

Findings:

1. **Initialisation was the sequence search's problem, mostly.** Reward-initialised vs goal-initialised sequence
   search on the identical weights: 76.2 → **175.2**, 113.1 → **133.9**, 148.4 → **237.9**, 127.8 → **230.6** — the
   gap to your baseline shrank from −92 / −20 / −128 / −176 to −9 / −14 / −27 / −51.
2. **It now beats the single-z search**, which does *not* benefit from starting at your z: sequence-best − single-z
   search = **+77.8 / +52.8 / −36.0 / +6.7**. Starting ES at a good latent and then optimising a saturated cost moves
   it off the good basin (fb_best 184.2 → 97.4).
3. **With this initialisation the sequence *population mean* is the artifact worth taking**, not the best sample:
   `seq_mu` ≥ `seq_best` on both FB-CPR copies (265.3 vs 237.9, 291.6 vs 230.6) and it is the only searched latent
   that beats your baseline on `fbcpr_best`/`fbcpr_latest` (+0.7 / +9.7).
4. **But the honest verdict is that the differences are now inside the measurement noise** — see the box below. On
   the FB checkpoints the sequence search is within 5-10 % of `reward_inference`; on FB-CPR it is still behind.

### The `reward_inference` baseline was not reproducible (measured, now fixed)

Rounds 3 and 4 used byte-identical `ckpt_v3` weights, `--seed 0` and the same 10 eval episodes, yet the
`reward_inference` row moved: per-cell changes of **+223.6 / −253.0 / +89.8 / −183.8**, mean |Δ| per cell **14-79**
points, six-task means 168.3 → 184.2, 132.8 → 147.8, 276.7 → 264.6, 304.0 → 281.9, and align shifted 0.016-0.057.
Cause: `reward_inference` averages over a 50 000-transition Monte-Carlo sample, and `DictBuffer.sample()` draws from
the **global** torch RNG (`metamotivo/buffers/buffers.py:92-93`, `torch.randint(0, len(self), (batch_size,))`) which
nothing in the pipeline seeds — so the latent depends on how much randomness the process consumed first. Fix now in
`so101_latent_search.py:baseline_zs`: `torch.manual_seed(seed)` immediately before the call. Verified: two separate
processes, same flags → identical latent (`align 0.5676`, `reward 43.68`, `reach`, 20 000 samples).
**Every pre-round-4 number in this file predates that fix**, so no per-cell difference below ~±60 reward should be
read as a method effect.

Reproduce round 4:

```bash
bash temp/latent_v4_search.sh                     # resumable; GPU 2; z_0 = reward / rewardz
temp/aggregate_latent_search.py --roots logs/latent_search/v4_single --out renders/latent_rewardinit_v4 --z0 reward
temp/aggregate_latent_seq.py    --roots logs/latent_search/v4_seq    --out renders/latent_rewardinit_seq_v4 --z0 rewardz
temp/latent_round_means.py --roots v2_single v3_single v4_single v2_seq v3_seq v4_seq
```

Tables `logs/latent_search/table_v4_{single,seq}.txt`, `table_rounds.txt`, `table_v4_seq.csv`; figures
`renders/latent_rewardinit_v4.png`, `renders/latent_rewardinit_seq_v4_v4_seq.png`. The goal-initialised (round-3)
figures are kept separately and labelled: `renders/latent_goalinit_v3_single_v3_single.png`,
`renders/latent_goalinit_seq_v3_v3_seq.png`.

## Results (2026-12-06, round 3 — goal-initialised): the checkpoints improved and the search's edge disappeared (`ckpt_v3`)

Snapshot taken 13:23 UTC by `temp/latent_v3_snapshot.sh` and hashed against round 2: **`fb_best` is byte-identical**
(`cf377117c4492058`, its `best checkpoint` has not moved since 10:35 UTC), the other three are new. The two trainers
had improved a lot meanwhile — their own six-task eval best went **166.58 → 230.07** (FB) and **63.55 → 286.49**
(FB-CPR). Free reproducibility check on the identical checkpoint: `fb_best` reproduced its round-2 align costs
*bit-for-bit* (reach 0.0621 → 0.0155, lift_center 0.5524 → 0.0900) and its sequence rows are identical
(85.6 / 76.2 / 84.8 / 40.1), so any difference in the other rows is the weights, not the pipeline.

Six-task mean dense eval reward (10 paired episodes, seed 1000):

| checkpoint | `goal` | `trajmean` | **`reward_inference`** | latent search (ES) | ES pop-mean | `track` | seq LSO best | seq LSO pop-mean | random z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fb_best` | 93.8 | 70.6 | **168.3** | 114.4 | 92.7 | 85.6 | 76.2 | 84.8 | 22.5 |
| `fb_latest` | 101.4 | 91.3 | **132.8** | 108.5 | 94.9 | 69.6 | 113.1 | 65.3 | 32.0 |
| `fbcpr_best` | 98.8 | 91.7 | 276.7 | **297.8** | 141.7 | 81.0 | 148.4 | 123.6 | 19.1 |
| `fbcpr_latest` | 100.8 | 106.4 | **304.0** | 217.7 | 208.0 | 80.4 | 127.8 | 121.3 | 19.1 |

Mean delta vs `reward_inference` (searched z − reward z, 6 tasks): **−53.9** (`fb_best`), **−24.3** (`fb_latest`),
**+21.1** (`fbcpr_best`), **−86.3** (`fbcpr_latest`). Sequence best vs `reward_inference`: **−92.2 / −19.7 / −128.3 /
−176.2**; sequence best vs the single-z search: **−38.2 / +4.7 / −149.6 / −90.1** (it loses on three of four).

Round over round (six-task means, `reward_inference` / latent search / sequence best):

| checkpoint | round 1 | round 2 | round 3 |
| --- | --- | --- | --- |
| `fb_best` | 162.2 / 116.1 / — | 164.6 / 114.4 / 76.2 | **168.3 / 114.4 / 76.2** (same weights) |
| `fb_latest` | 141.2 / 142.4 / — | 199.8 / 96.0 / 107.3 | **132.8 / 108.5 / 113.1** |
| `fbcpr_best` | 62.8 / 135.4 / — | 141.1 / 168.8 / 162.7 | **276.7 / 297.8 / 148.4** |
| `fbcpr_latest` | 65.6 / 143.5 / — | 112.2 / 233.1 / 146.6 | **304.0 / 217.7 / 127.8** |

Findings:

1. **Your own method closed the gap.** `reward_inference` went 62.8 → 141.1 → 276.7 on `fbcpr_best` and 65.6 → 112.2
   → 304.0 on `fbcpr_latest`; the latent search's advantage on FB-CPR (it was +73 and +78 in round 1, +28 and +78 in
   round 2) is now +21 on one checkpoint and negative on the other. On the FB checkpoints it was already losing and
   still is.
2. **Align saturation, again and more sharply.** On `fbcpr_latest/lift_left` the reward z sits at align **0.015** and
   scores **648.3**; the searched z is at **0.023** and scores **235.6**. On `lift_far_right`: align **0.073 → 748.5**
   vs **0.013 → 314.5**. The cost calls the worse latent closer to the expert. Once the numbers are of order 0.01-0.1
   the objective has no ranking power — this is the main reason the search stopped paying off.
3. **Where the search still pays**: cells where the reward z is still far from the expert. `fbcpr_best/lift_center`
   110.2 → **377.1**, `fbcpr_latest/lift_center` 83.2 → **255.0**, `fbcpr_latest/lift_right` 41.9 → **155.0**,
   `fb_latest/lift_center` 130.2 → **200.5**, `fb_best/lift_right` 41.9 → **155.0**. That is the profile to look for:
   reward-z align ≥ ~0.13 and the search helps; below ~0.05 it hurts.
4. **The sequence search is not worth it at these settings** — per-step latents now lose to a single searched z on
   every checkpoint (best case `fb_latest` +4.7), and even their population mean does not recover it.
5. **Cross-run reproducibility**: the sequence phase re-scores the single-z latents on its own episodes (`single_*`
   rows, fixed `--single-phase` path), and those rows match the single-z phase's own rows to ±0.5 reward and ±0.002
   align — e.g. `fbcpr_latest/lift_left` single_reward 0.015 → 648.3 in both. Comparing across runs is safe.

Reproduce (round 3 ran on **GPU 2** at the operator's request; on a contended GPU the single-z phase is ~3x slower,
400 s per 40-generation search):

```bash
bash temp/latent_v3_snapshot.sh                       # freeze + hash the live checkpoint dirs
bash temp/latent_v3b_search.sh                        # resumable: skips tasks with a summary.json
.venv/bin/python temp/latent_round_means.py --roots search_es v2_single v3_single v2_seq v3_seq
.venv/bin/python temp/aggregate_latent_search.py --roots logs/latent_search/v3_single
.venv/bin/python temp/aggregate_latent_seq.py --roots logs/latent_search/v3_seq
bash temp/latent_v3_videos.sh                         # re-renders the by-task clips over the round-2 paths
```

Tables: `logs/latent_search/table_rounds.txt`, `table_v3_single.txt`, `table_v3_seq.{csv,txt}`; figures
`renders/latent_search_comparison_v3_single.png`, `renders/latent_seq_comparison_v3_seq.png`.

## Videos

`temp/render_latent_videos.sh` + `temp/render_latent_search.py` write, per (checkpoint, task) cell, into
`renders/latent_videos/`:

- `<ckpt>_<task>_align.mp4` — the rollouts the align cost is measured on. Every panel starts from the **expert
  episode's own initial state** (restored the way `--selftest` validates) and the panels are: the expert
  replaying its stored actions (cost 0.000 by construction), the searched z, the reward-search z, and
  goal_inference. The burned-in number is `1 - mean_{t<=i} cos(B(s_t), B(g_t))` revealed step by step, so it is
  the search objective itself, not the env reward.
- `<ckpt>_<task>_eval.mp4` — the evaluation protocol (ordinary `reset(seed=1000)`, focus 0, full episode) whose
  rewards are in the tables above.

Gotcha that shapes the driver: **MuJoCo's EGL renderer faults after a few create/close cycles in one process**
(renderers 0-3 fine, the 4th core-dumps with rc=139), and calling `env.close()` **after** rendering is worse still
(`Invalid call to glfwDestroyWindow(): function has not been loaded` then `free(): double free detected in tcache
2`). The driver runs **one python process per (checkpoint, task, video)**, the script never closes a rendered env
and exits with `os._exit(0)` after `mimsave`; existing mp4s are skipped, so a re-run resumes. All 48 cells rendered
rc=0 (17 MB).

What the frames show (contact sheets:
`ffmpeg -i V.mp4 -vf "select='eq(n\,0)+eq(n\,40)+eq(n\,80)+eq(n\,119)',tile=1x4,scale=1900:-1" -frames:v 1 S.jpg`):

- **A low align cost really does mean the arm follows the expert.** `fb_latest/lift_left` (cost 0.041): the expert
  grips and lifts; the searched z mirrors the elbow path with the cube staying in the gripper (running cost
  0.022 -> 0.062 by frame 119), while the reward-search z swings the elbow up and leaves the cube on the table
  (0.241 -> 0.753) and goal_inference drifts (0.044 -> 0.151) — yet that same reward z scores *more* on the seeded
  eval (173 vs 120), because it hoists from a fresh reset without imitating anything.
- `fbcpr_best/lift_right` (align 0.403 -> 0.214, eval 44.2 -> 155.6): the searched z reproduces the expert's long
  horizontal reach over the cube (0.130 -> 0.248); the reward-search and goal z both diverge down to the table edge
  (~0.55). At cost ~0.25 the gross arm pose matches but the grasp does not — the cost measures the backward-map
  embedding of the state, not contact.
- The regressions are not "aligned well but reward fell": in `fb_best/lift_center` and `fb_best/lift_far_left`
  (costs 0.24-0.34) **no** z panel lifts the cube at all — the search fails to imitate from that checkpoint, which
  is also where its align objective stops tracking dense reward.

### Per-task folders (`renders/latent_by_task/`)

To compare methods *within one task* the clips are filed one folder per task instead of one name per clip:

```text
renders/latent_by_task/<task>/{v1,v2}_{align,eval}_<checkpoint>.mp4      # 4 checkpoints x 2 kinds x 2 rounds
```

`v1_*` are copies of the first round (the `ckpt_snapshot` checkpoints: 4 panels — expert replay, the searched z,
the reward-search z, `goal_inference`). `v2_*` are the same protocol on the current checkpoints (`ckpt_v2`) with
**6 method panels**: `LATENT SEARCH z`, `LATENT SEARCH pop-mean z`, `SEQ SEARCH best`, `SEQ SEARCH pop-mean`,
`REWARD SEARCH z`, `goal_inference z`.

- align view: the expert panel first, so **7 panels, 4480x480**, 120 frames (the search scored the first 60). Each
  panel prints its running align cost, and the view restores each episode's own initial state so the cost is
  measured against the reference the panel is supposed to follow.
- eval view: **6 panels, 3840x480**, 200 frames (100 for reach) from `reset(seed=1000)` — episode 0 of the protocol
  the dense-reward tables come from. It has no expert panel (that protocol has no reference rollout), and the cost
  printed in each panel is still the running align cost against the expert reference, which this protocol never
  tries to satisfy — read it as a diagnostic, not as the objective.

Driver: `temp/latent_v2_videos.sh` (copies the v1 clips, then renders the v2 ones, skipping files that already
exist; 48 clips in ~9.5 min, one python process per clip because the EGL renderer core-dumps after a few
create/close cycles in one process). `temp/render_latent_search.py` takes `--snap <snapshot dir>` and `--prefix v2`
for this layout, and renders only the `--methods` a run actually has latents for (a single-z run started with
`--dataset-root ""` has no `reward` row), printing `no latents for [...]` — the drop is kept in a local variable so
one sparse task cannot narrow the panels of the tasks after it.

## Cost functions: `align`, `reward`, `hold` (round 5)

Both searchers take `--objective {align,reward,hold,both}`. The point of round 5 is that we never established
which cost actually ranks latents the way the task does, so all three are searched and then judged on the *same*
held-out eval protocol.

| cost | what it measures | how it is computed | why it is suspect |
| --- | --- | --- | --- |
| `align` | 1 − mean cos of the checkpoint's own `backward_map` embeddings against an expert trajectory | `AlignProblem.align_cost` / `SeqAlignProblem.align_r`, reference = `--ref-episodes` expert episodes, each roll-out started at that episode's own frame-0 state | saturates near 0 on the current checkpoints and then stops ranking (see round 3: align 0.015 → 648 reward vs align 0.023 → 236) |
| `reward` | the env's dense return, normalised by the per-step ceiling the trainer itself uses (`REWARD_SCALE`: lift 8.0, reach 2.5) | `return_cost` / `return_r`: roll-outs from `--cost-seeds` ordinary `reset(seed=s)` starts, disjoint from `--eval-seed` | this is the quantity the user reports as anti-correlated with success; it is farmable by dragging the cube along the table |
| `hold` | how close each timestep is to the env's **own success predicate** | `hold_signal(env)` (in `so101_latent_search.py`, imported by the sequence searcher), averaged over the same cost seeds | a soft predicate still rewards only near-misses; the bands below were chosen from measurements, not theory |

`hold_signal(env, strict=False)` returns 0..1 per step. For **lift** it is `(cube z − object_start_height) / 0.10` clipped, times
`(0.30 − |cube z − dynamic_goal_pos[2]|) / 0.30` clipped. For **reach** it is `(0.07 − ‖gripper site −
dynamic_goal_pos‖) / 0.04` clipped, i.e. centred on the env's own 5 cm radius (`src/environment.py:547`, `:550`,
`:810-811`). The roll-out divides the accumulated signal by the *full* horizon, so dropping the cube is charged
for the rest of the episode.

Two measurements forced the band choice:

- A raw threshold predicate is useless as a search cost: across rounds 1-4, success was **constant at 0 in 32 of
  the 46 cells** that had at least four latents to compare.
- A 4 cm ramp around each threshold is also useless: `temp/probe_hold.py` measured that a fixed z moves the cube
  at most **0.036 m** in 150 steps and leaves `|cube z − goal z|` at 0.17-0.21 m, so the first version scored
  `hold 1.0000` for *every* candidate (flat cost, no gradient — `logs/latent_search/smoke_hold/…`). The wider
  lift bands do separate: 0.006 (random z) vs 0.014 (goal z) on `fbcpr_best/lift_left`, 0.006 vs **0.192** on
  `fb_best/lift_left`. For reach the tight predicate-anchored ramp is the discriminative one (per-seed 1.000 vs
  0.000), so the two tasks deliberately use different band widths. ES/LSO score by **rank**, so only the ordering
  matters, not the absolute scale.

Is the dense reward really anti-correlated with success? Over the 2,051 scored rows of rounds 1-4: all rows
Pearson **−0.07** (Spearman −0.11), lift rows **+0.21**, reach rows **+0.31**. Within a cell (same checkpoint and
task, across methods) 33 cells correlate positively, 7 negatively — and those 7 are almost all reach. The real
problem is not the sign but the decoupling: the top-reward cells of the whole study (834.5, 834.2, 803.5, 755.9 —
all `lift_far_right` on the FB-CPR checkpoints) have **success 0.00**, while the only cell that ever reached
success 1.00 (`ckpt_v3__fb_best/lift_left`, the per-step search) earns 381.8. `Workspace.eval`
(`src/fb_train.py:429`) reports only mean dense reward, which is why no training log shows this.

First smoke of the `hold` cost (`logs/latent_search/smoke_hold2/ckpt_v3__fb_best/lift_left`, 16 candidates, 8
generations, 5 eval episodes) — the cost is alive and it moves the metric:

| z | hold cost | align | eval reward | success |
| --- | --- | --- | --- | --- |
| `reward_inference` | 0.822 | 0.368 | 317.1 | 0.20 |
| `goal_inference` | 0.977 | 0.081 | 141.9 | 0.00 |
| `trajmean` | 0.991 | 0.132 | 93.2 | 0.00 |
| random | 0.994 | 0.794 | 15.7 | 0.00 |
| hold-searched best | 0.977 | 0.064 | 135.7 | 0.20 |
| hold-searched **pop-mean** | 0.905 | 0.192 | 153.3 | **0.60** |

Read it honestly: the population mean of the hold search is the only single z in that cell above 0.20 success,
but with 5 eval episodes 0.20 vs 0.60 is not a result, and the hold ranking of the four baseline z's did not
track their success. That is why the probe runs the full protocol: `temp/latent_hold_probe.sh` (single z and
per-step z, 4 checkpoints × 4 tasks, 30 eval episodes, 1 search seed) — a probe, not a verdict.

### The soft ramp alone does not optimise success — add the predicate (`HOLD_STRICT_WEIGHT`)

The first `hold` cost was the soft ramp only, and two diagnostics showed the search was reducing the wrong thing
(`temp/analyze_hold.py`, `temp/probe_hold2.py`):

- across **21 hold-phase rows** written by that version, `max(hold_soft) = 0.0315` everywhere — the ramp term was
  numerically flat over the horizon, while the align-reduction the search did achieve came from the wide ramp.
- the **only** row in that set with held-out success (`single_search`, 0.10) had a *high* hold cost (0.744) and the
  lowest-ramp rows had success 0.00. The soft ramp was, if anything, anti-correlated with the env predicate.
- the predicate itself is not flat: on `fb_best/lift_center` the production `reward` latent satisfies it at steps
  30 and 75 of 150 (`max dz_from_table 0.0595`, `min |dz-goal| 0.2009`), but that is 2 of 150 steps, so a pure 0/1
  cost is also nearly flat.

So the cost is now the **blend** `1 − mean_t[(1 − w)·soft + w·strict]` with `HOLD_STRICT_WEIGHT = 0.5`, where
`hold_signal(env, strict=True)` returns the env's own predicate as 0/1 — lift `cube z − object_start_height > 0.05`
AND `|cube z − dynamic_goal_pos[2]| < 0.05` (`src/environment.py:547`, `:550`), reach `‖gripper site −
dynamic_goal_pos‖ < 0.05` (`:810-811`). Both searchers use it (`hold_cost` in the single-z module, `hold_r` + the
`(1-w)/w` blend in `SeqAlignProblem.score`), and both now write `hold_cost, hold_soft, hold_strict` columns.

That made the cost select for success for the first time (`logs/latent_search/smoke_hold4/ckpt_v3__fb_best/lift_left`,
CPU-only run — `--device cpu`, so it never touched the training GPU — 8 generations, 4 cost starts, 5 eval episodes):

| z | hold cost | **hold_strict on the search's own roll-outs** | eval reward | eval success |
| --- | --- | --- | --- | --- |
| `goal` | 0.996 | 0.0000 | 99.6 | 0.00 |
| `trajmean` | 0.995 | 0.0000 | 61.6 | 0.00 |
| `reward_inference` | 0.989 | 0.0000 | 273.7 | 0.20 |
| random | 0.996 | 0.0000 | 14.6 | 0.00 |
| **hold-searched best** | 0.924 | **0.0283** | 157.4 | **0.40** |
| hold-searched pop-mean | 0.978 | 0.0017 | 62.4 | 0.00 |

The searched z is the only candidate that ever satisfies the predicate during the search (10× any baseline) and it
doubles held-out lift success while *lowering* dense reward — the signature behaviour a success-shaped cost should
have. `temp/latent_r5_report.py` now prints this `hold_strict` delta as its main verdict, because the search's own
roll-outs give hundreds of samples per cell, unlike 10-30 held-out episodes.

One bug cost a whole phase on the way: `hold_soft` / `hold_strict` are **per-step** `(n, S)` matrices while
`align_cost` / `task_cost` / `hold_cost` are already per-candidate `(n,)` scalars. Writing `float(sc.hold_soft[0])`
raised `TypeError: only length-1 arrays can be converted to Python scalars` **after** the search for every task in the
phase had already run, so `r5_seq_reward_run1` spent ~70 min of GPU and wrote 0 cells. The fix aggregates over the
scored horizon (`float(np.mean(sc.hold_soft[0]))`), which is also the quantity the cost optimises;
`temp/latent_r5_seqreward_fix.sh` waits for `r5_sweep.done` and re-runs only that phase.

---

## Results (2026-12-07, round 5): the cost function matters far more than the z form

Round 5 is the first round built to answer the question rather than describe it: **both z forms** (one z per task
with ES, one z per timestep with LSO) searched under **three cost functions** (`align`, `reward`, `hold`), then every
resulting latent scored on the **same 30 held-out episodes** (`reset(seed=1000)`, the training-eval protocol) across
4 checkpoints x 4 tasks, with both searches starting from `z_0 = reward_inference`. Tables come from
`temp/latent_r5_report.py` (per-cell CSV: `logs/latent_search/r5_cells.csv`, 544 rows).

**All 18 phase directories finished 16/16 = 288 cells, three independent search seeds each** (`r5d_sweep.done`
at 2026-12-07T07:08:57Z). The intermediate `temp/latent_r5b_search.sh` driver was SIGTERMed at 18:51 when the Pi
session that launched it exited — the same failure mode AGENTS.md documents for ordinary `bg_run` tasks — and
`temp/latent_r5d_search.sh` resumed it per task (skipping any task with a `summary.json`), launched detached with
`setsid` + `surviveReload: true`. Wall clock once GPU 2 was uncontended: **~15 min per single-z phase and ~25 min
per per-step phase** (not the 1.7-2 h/task I first budgeted), so the whole 288-cell grid cost ~4 h of driver time.
The table in the next subsection was written from the first 112 cells (one seed) and is kept only as the record of
what the provisional numbers looked like; **the FINAL subsection below it is the one to quote**.

### FINAL tables — 3 search seeds, 288 cells

Mean over the 16 cells of (searched latent − production `reward_inference` latent) on 30 paired held-out episodes,
with the seed-to-seed spread taken seriously (`up`/`down` = cells better/worse; `>SD`/`<−SD` = cells whose delta
exceeds that cell's own seed SD; median SD over cells):

| phase | mean Δ | median Δ | up/down | >SD | <−SD | median seed SD | success Δ | cells with success up |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single z, `align` | **−25.0** | −28.6 | 6 / 10 | 3 | **7** | 47.5 | −0.003 | 6/16 |
| single z, `reward` | **+115.5** | +37.5 | **13 / 3** | **8** | **0** | 79.2 | +0.083 | 10/16 |
| single z, `hold` | +59.2 | +4.5 | 9 / 7 | 4 | 3 | 89.8 | **+0.123** | **12/16** |
| per-step, `align` | +1.0 | +3.3 | 10 / 6 | 5 | 1 | 15.0 | +0.043 | 4/16 |
| per-step, `reward` | +47.0 | +25.2 | **13 / 3** | **9** | **0** | 18.3 | +0.072 | 5/16 |
| per-step, `hold` | +32.9 | +12.3 | 11 / 5 | 2 | 3 | 36.4 | +0.083 | 7/16 |

Held-out success of the searched latent, against **0.033** for the production z: single `hold` **0.156**, per-step
`hold` 0.116 (hybrid 0.117), single `reward` 0.115, per-step `reward` 0.105 (hybrid 0.106), per-step `align` 0.076,
single `align` 0.029.

Cost function vs cost function at equal budget (searched z): `single reward − align` **+140.5 (15/16 wins)**,
`single hold − align` +84.2 (12/16), `single hold − reward` −56.3 (2/16), `seq reward − align` +46.0 (11/16).
Form vs form at equal cost: `align` favours per-step (+26.0, 12/16) but **`reward` favours one z per task
(−68.5, 7/16)** and `hold` also favours it (−26.3, 9/16).

Best and worst cells, with seed SD: worst are all `align` — `fbcpr_latest/lift_far_right` **−304** (SD 102),
`fb_best/lift_left` **−269** (SD 21, and its success falls 0.23 → 0.00), `fb_best/lift_far_right` −125 (SD 89).
Best: `single hold / fbcpr_best/lift_center` +500 (SD 405, success 0.19, own-roll-out predicate 0.17),
`single reward / fbcpr_latest/lift_center` **+454 (SD 77)**, `single align / fbcpr_best/lift_center` +433 (SD 281).

Population-mean z is only useful for the per-step form: `seq` pop-mean +38.0 (`reward`) / +24.9 (`hold`), while the
single-z pop-mean **loses** to the best sample by −33.3 (`reward`) and −91.8 (`hold`). The per-step hybrid (searched
head + production tail) is the best per-step row under every cost: +11.6 / +66.1 / +45.8.

### Verdicts (mean over the 16 cells; delta vs the production `reward_inference` latent, wins = cells it beat it)

Three seeds, so every number below is the FINAL one:

| form + cost | searched z reward delta | wins | **success delta** | hold-predicate delta on its own roll-outs | cells beyond seed SD |
| --- | --- | --- | --- | --- | --- |
| single z, align | −25.0 | 6/16 | −0.003 | +0.008 (2/16) | 3 up, **7 down** |
| single z, reward | **+115.5** | **13/16** | +0.083 | +0.044 (8/16) | **8 up, 0 down** |
| single z, hold | +59.2 | 9/16 | **+0.123** | **+0.087 (14/16)** | 4 up, 3 down |
| per-step, align | +1.0 | 10/16 | +0.043 | +0.013 (2/16) | 5 up, 1 down |
| per-step, reward | +47.0 | **13/16** | +0.072 | +0.024 (9/16) | **9 up, 0 down** |
| per-step, hold | +32.9 | 11/16 | +0.083 | +0.042 (10/16) | 2 up, 3 down |
| per-step hybrid, reward | +66.1 | **14/16** | +0.074 | +0.024 (9/16) | — |
| per-step hybrid, hold | +45.8 | 11/16 | +0.084 | +0.036 (10/16) | — |

Held-out **success rate** of the searched latent (production latent = 0.033):

| | align | reward | hold |
| --- | --- | --- | --- |
| single z | 0.029 | 0.115 | **0.156** |
| per-step | 0.076 | 0.105 (hybrid 0.106) | 0.116 (hybrid 0.117) |

Per-checkpoint reward delta of the searched latent (mean of its 4 tasks), which is where the split shows:

| | fb_best | fb_latest | fbcpr_best | fbcpr_latest |
| --- | --- | --- | --- | --- |
| single z, align | **−119.7** | −37.8 | +94.0 | −36.3 |
| single z, reward | −22.3 | +111.1 | **+235.6** | +137.8 |
| single z, hold | −40.4 | +58.7 | +150.7 | +67.9 |
| per-step, align | −2.4 | +11.6 | −4.1 | −0.9 |
| per-step, reward | +63.7 | +38.9 | +35.0 | +50.5 |
| per-step, hold | +31.4 | +15.4 | +22.7 | +62.2 |

### Per checkpoint (mean over its 4 tasks, delta vs the production latent, and held-out success prod → searched)

| phase | fb_best | fb_latest | fbcpr_best | fbcpr_latest |
| --- | --- | --- | --- | --- |
| single z, align | **−119.7** (0.08→0.02) | −37.8 (0.02→0.03) | +94.0 (0.02→0.03) | −36.3 (0.02→0.03) |
| single z, reward | −22.3 (0.08→0.09) | +111.1 (0.02→**0.22**) | **+235.6** (0.02→0.09) | +137.8 (0.02→0.06) |
| single z, hold | −40.4 (0.08→0.14) | +58.7 (0.02→**0.21**) | +150.7 (0.02→0.18) | +67.9 (0.02→0.09) |
| per-step, align | −2.4 (0.08→0.18) | +11.6 (0.02→0.10) | −4.1 (0.02→0.01) | −0.9 (0.02→0.01) |
| per-step, reward | +63.7 (0.08→**0.33**) | +38.9 (0.02→0.06) | +35.0 (0.02→0.01) | +50.5 (0.02→0.02) |
| per-step, hold | +31.4 (0.08→**0.31**) | +15.4 (0.02→0.07) | +22.7 (0.02→0.01) | +62.2 (0.02→0.07) |

Two things this view shows that the phase means hide: the **per-step task-aware rows are positive on all four
checkpoints** (`per-step reward` +35 to +64, `per-step hold` +15 to +62), i.e. they are the most *consistent*
recipe, while the single-z task-aware rows carry the biggest gains but go negative on the plain-FB copy. And the
align cost is negative on three of four checkpoints in both forms — with a good checkpoint there is nothing left
for an imitation objective to teach.

### What this says

1. **The cost function is the lever, not the z form.** At equal budget, swapping `align` for the env's own return
   moves the searched latent by **+140.5 mean reward (15/16 wins)** for one z per task and +46.0 (11/16) for the
   per-step form; the success-shaped `hold` cost is +84.2 (12/16) over `align`. The `align` cost — everything
   rounds 1-4 used — is worth **nothing** on the task here (−25.0 reward, success delta −0.003, and 7/16 cells
   significantly worse than the production latent). Switching `align` → `reward` is also worth **+303.5** on the
   single-z align row of the best cell (`fbcpr_best/lift_center`: −108 → +396).
2. **Only the task-aware costs ever produce a significant win, and `reward` never loses.** `single reward` has 8
   cells beyond their own seed SD and **zero** cells significantly worse; `single align` is the mirror image (3 up,
   7 down). That asymmetry is the cleanest signal in the whole study.
3. **`hold` is the cost that buys success; `reward` is the cost that buys return.** Held-out lift success 0.156
   (single `hold`) and 0.116 (per-step `hold`) against 0.033 for the production latent, and `hold` is the only cost
   that raises the predicate rate on the search's own roll-outs in a large majority of cells (14/16, +0.087). On
   dense return `reward` wins (+115.5 vs +59.2). This is the round-1..4 decoupling expressed as a choice of cost.
4. **One z per task is still the better form once the cost is task-aware.** At equal cost: `align` favours per-step
   (+26.0, 12/16) — expected, since align is exactly what per-step latents can fit — but `reward` favours the single
   z (**−68.5 for per-step**, 7/16) and `hold` also favours it (−26.3, 9/16). The per-step form's advantage lives
   entirely inside the reference-fitting objective.
5. **The hybrid is the best per-step row under every cost** (+11.6 align / +66.1 reward / +45.8 hold, 14/16 wins on
   `reward`): searched latents for the first 60 steps, production latent for the rest. If you want per-step latents,
   take the hybrid rather than the pure sequence.
6. **Population-mean z keeps losing to the best sample under task-aware costs** (single `reward` −33.3, single
   `hold` −91.8) — the opposite of the align-cost rounds, where `search_mean_z` often looked better. For the
   per-step form the pop-mean stays competitive (+38.0 / +24.9), because LSO's mean is a smoothed sequence rather
   than an average of unrelated points on the sphere.

The honest summary for the question the round was built around: **at a task-aware cost, one z per task beats one z
per timestep** (+115.5 vs +47.0 on return, +59.2 vs +32.9 on success-shaped cost), and the per-step form only wins
when the objective is reference imitation, where it merely fits the reference better.

Reproduce: `.venv/bin/python temp/latent_r5_report.py --tasks "reach lift_center lift_left lift_far_right"` (per-cell
CSV `logs/latent_search/r5_cells.csv`, 672 rows, `reward_mean` already averaged over the three seeds and
`reward_sd_seeds` the seed-to-seed SD). The four-task means in this section must not be mixed with the six-task
means of rounds 1-4.

### Why the align cost keeps losing: cost-vs-outcome correlation, 3 seeds

Correlation of each cell's *optimised* cost with its held-out dense return (searched latents only):
`single align −0.08`, `single reward −0.34`, `single hold −0.65`, `seq align −0.45`, `seq reward −0.62`,
`seq hold −0.51` — negative in every cell group, because the reward column is the *production* latent's row for the
align group. Read across the phase groups instead: within one cost, doing better on that cost does not predict a
better return either, which is the same saturation measured in round 3 (`lift_left` at align 0.015 returning 648
while align 0.023 returns 236). The cost that *is* the task (reward, hold) transfers because it does not have to
predict anything.

Seed noise is not small and must be quoted: median seed-to-seed SD per cell is 47.5 (single align), 79.2 (single
reward), 89.8 (single hold), 15.0 (seq align), 18.3 (seq reward), 36.4 (seq hold) on a 0-200-ish scale. That is why
the provisional single-seed round-5 numbers I posted earlier (single hold +131.3, per-step hold −45.8) moved so much
once runs 2-3 landed.
