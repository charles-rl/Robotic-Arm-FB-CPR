# Audit report — ranked by effect (2026-12-07, finishing `temp/audit_2026-12-07`)

Scope: `src/environment.py`, `src/train.py`, `src/fb_train.py`, `temp/fb_cpr_train.py`,
`src/latent_search/`, training logs in `logs/`, NAS checkpoints/datasets. No core files changed.
All new scripts/results live in this folder (`final/scripts/`, `final/results/`).

Scripts (run commands in their headers):

| script | what it proves |
|---|---|
| `scripts/smoke_rewards.py` | lift dense-reward farm arithmetic; lift `_compute_fb_reward` xy-blindness; z-only success predicate; reach goal-dependence |
| `scripts/smoke_cpr_discriminator.py` | trained FB-CPR discriminator separates by `‖z‖`, not by observation (real checkpoint, GPU 2) |
| `scripts/analyze.py` → `results/analysis.json` | reward↔success correlations, FB-vs-CPR pairs, cost/search paired deltas, log-discrimination check |

Predecessor smoke `../scripts/smoke_fb_reward.py` re-run: **PASS** (focus-aware `_compute_fb_reward` is correct).

---

## Verdicts on USER_TODO.md first

### 1. Anti-correlated reward and success — true between cells, false within a cell

R5 cells (`logs/latent_search/r5_cells.csv`, n=672; `results/analysis.json`):

| split | Pearson r(reward, success) | Spearman |
|---|---|---|
| pooled all | **+0.106** | **−0.217** |
| pooled lift only | +0.236 | +0.318 |
| pooled FB / FB-CPR family | +0.648 / −0.120 | +0.011 / −0.348 |
| **within-cell demeaned** (same ckpt/task/form/cost) | **+0.378** | **+0.394** |
| between-cell means | −0.194 | −0.402 |

Lift reward bins are non-monotonic: success 0.163 at reward 200–400 vs 0.059 at 400–800.
Split by family (lift): FB 400–800 bin success **0.73** (n=7); FB-CPR 400–800 bin success
**0.010** (n=96). So the "anti-correlation" is mostly a between-cell/FB-CPR artefact:
FB-CPR latents farm lift reward without lifting (see Critical #2). Within a fixed
checkpoint/task/search, higher reward *does* track success moderately (+0.38/+0.43 lift).

### 2. FB vs FB-CPR — CPR wins reward, FB wins success; and CPR-as-run never actually ran CPR

Paired production latents (`z_reward`, unique cells: 4 tasks × best/latest, final_analysis logic):

- dense reward: CPR − FB mean **+181.6**, CPR wins 6/8 pairs — +512/+595 of that from
  `lift_far_right` alone (success 0.00 on both). Excluding far_right: +57.7, wins 4/6.
- success: CPR − FB mean **−0.032**, CPR wins **0/8**, ties 5/8. `lift_left` best: FB 0.233 vs CPR 0.000.

Production-probe success (20 eps/task, `logs/fb_probe_*.log`): FB lift **6/120**
(left 3/20, far_left 3/20) vs CPR lift **0/120** at 20 eps (0/104 at 40 eps in follow-ups),
while CPR's mean rewards are higher on exactly the zero-success tasks (e.g. left 521 with
30 mm max lift; far_right ≈755 with ≈3 mm max lift). Both are near-zero vs the TQC experts
(18–20/20 under the same predicates).

**But this comparison does not test FB-CPR-the-algorithm**, because the discriminator was
trained against zero-vector negatives (Critical #1). As implemented, fbcpr_run1 ≈ plain FB
plus a constant-scaled actor loss. Any "CPR beats / loses to FB" claim from these two runs
should be retired until CPR is retrained with the fix.

### 3. Best cost function

Paired `SEARCHED` latents, R5 (16 cells/form; `results/analysis.json`):

| comparison | Δreward | Δsuccess | wins |
|---|---|---|---|
| single: reward − align | **+140.5** | +0.086 | 15/16 |
| single: hold − align | +84.2 | **+0.126** | 12/16 |
| single: hold − reward | −56.3 | +0.040 | 2/16 (reward) |
| seq: reward − align | +46.0 | +0.029 | 11/16 |
| seq: hold − reward | −14.1 | +0.011 | 3/16 |

- **Maximise dense reward → `reward` cost.** Maximise task success → `hold` cost; it is the
  only cost that buys success (single-hold vs production: +0.123 success, the largest gain;
  searched-latent success 0.156 vs 0.033 production per R5 tables).
- `align` is never best on either metric and is actively harmful as a single-z objective
  (−25.0 reward / −0.004 success vs production; 6/16 wins).
- Caveats: per-cell seed SDs are large (single-hold mean SD 132, single-reward 86), so
  single-cell deltas 〈 SD mean little; the *win counts / paired means* are the evidence.
  `hold` works because of its strict-predicate term (`HOLD_STRICT_WEIGHT=0.5`,
  `so101_latent_search.py:275`); the soft ramp alone bought 692 reward with 0.00 success in
  the documented probe. And `hold`'s strict term is itself z-only (xy-blind, Critical #5).

### 4. Best search

Delta vs production `z_reward`, same cell (R5):

| form × cost (SEARCHED) | Δreward | Δsuccess | wins |
|---|---|---|---|
| **single × reward** | **+115.5** | +0.083 | 13/16 |
| **single × hold** | +59.2 | **+0.123** | 9/16 |
| seq × reward | +47.0 | +0.072 | 13/16 |
| seq × hold | +32.9 | +0.083 | 11/16 |
| seq × align | +1.0 | +0.043 | 10/16 |
| single × align | −25.0 | −0.004 | 6/16 |

- **Single-z beats per-step seq at equal cost** (reward: +115.5 vs +47.0; hold success
  +0.123 vs +0.083) for a fraction of the compute. Seq also has a horizon mismatch:
  searched for 60 steps, last latent held for the remaining 140 (`so101_seq_search.py:281`).
- Best-sample `SEARCHED` > population-mean (`POP_MEAN`, negative for single-z) > nothing;
  `HYBRID` (seq head + production tail) ≈ seq-searched, not better than single.
- Production `z_reward` is a strong, free baseline: only single×{reward,hold} beat it
  consistently. Recommendation: default `z_reward`; use single-z ES with `reward` cost if
  reward is the target metric, `hold` cost if success is; do not use `align` cost or LSO
  sequences for decisions. (Round 3→4 start-latent effect for seq, +78, is real but still
  lands below single×reward.)

---

## Critical implementation findings (ranked)

### C1. FB-CPR discriminator is a ‖z‖ detector — CPR never received expert signal

`temp/fb_cpr_train.py:363-366` fills the train buffer's `z` with zeros ("shape placeholder…relabel replaces it").
In `metamotivo/fb_cpr/agent.py:163-181`, `update_discriminator(train_z=batch["z"])` is called
**before** `sample_mixed_z`/relabel replaces `train_z`, so negatives are `(train_obs, 0)`
while positives are `(expert_obs, expert_z)` with `‖expert_z‖=10`.

Evidence:
- Log (`logs/fb_cpr.log`, parsed in `analyze.py`): from the first 1k updates,
  `disc_expert_loss≈disc_train_loss≈0.00622` → implied logits ≈ **+5.09 / −5.09** (saturated
  separation, not collapse — earlier "discriminator is dead because losses are equal" reading
  was wrong). `mean_disc_reward≈+4.40` on relabeled batches, `Q_discriminator≈228 ≈ 4.4/(1−0.98)`:
  a discounted *constant*.
- Checkpoint smoke (`scripts/smoke_cpr_discriminator.py`, fbcpr_run1 best, GPU 2): on identical
  expert observations, switching z expert→zero moves the logit **10.10** units; switching the
  observation (matched→shuffled) moves it **0.07**. Random-sphere z scores +3.65 ("expert-like").
  Logit SD across observations ≈0.06–0.09.

Effect: critic reward ≈ constant for every non-zero z; actor CPR term
(`fb_cpr/agent.py:358`) is ≈ `−228·|Q_fb| − Q_fb`, i.e. plain FB with a rescaled actor loss.
Fix direction: feed the *relabeled/mixed* `train_z` to the discriminator (reorder in
`update()` or subclass), verify obs-sensitivity of logits, then retrain before any FB-vs-CPR claim.

### C2. Lift dense reward is farmable, and "best checkpoint" selects on it

`src/environment.py:586-602`: grasp reward (up to 3.0/step) needs only jaw force + EE near cube +
EE above table — no cube motion. Exact-formula decomposition (`smoke_rewards.py`):

| sustained behaviour | reward/step | ×200 eps | task success? |
|---|---|---|---|
| cube at goal, gripping (ideal) | 6.86 | 1372 | yes |
| gripping cube on table, never lifted | 4.04 | **807** | **no** |
| gripping, cube halfway (goal_dz=0.10) | 4.84 | **968** | **no** |
| gripping, lifted 0.06 (goal_dz=0.14) | 4.51 | 902 | no |

Selection compounds it: `src/fb_train.py:497-501` saves "best" by mean **raw** dense reward
over tasks (lift ≈750 dominates reach ≈40), evaluated with 10 episodes and a freshly
re-sampled `z` per episode (50k buffer sample from the global RNG at `fb_train.py:508-511`;
seeded only once at init, `:325`). Both effects are visible in the data (CPR far_right
+512/+595 at 0.00 success; reward-selected CPR best = 1/120 probe success while its final
weights lift far_right 1/20 held-high).

Fix direction: select checkpoints by the env success predicates (per task, success-rate
primary), seed/large-sample the inference z, raise eval episodes; report reward only as a
diagnostic. Never compare raw reward across tasks/checkpoints.

### C3. Reach results from fixed-z protocols are measurement artefacts

The 65-d FB obs contains no goal (`src/environment.py:169-172`); reach goals are re-sampled
every reset (`:891-911`). Production training eval handles this correctly — reset, *then*
infer z for that episode's goal (`src/fb_train.py:463-464`). The audit probes do not:

- `temp/fb_success_probe.py:145` infers z once per task **before any reset**, when
  `dynamic_goal_pos = [0,0,0]` (measured; base also `[0,0,0]`), i.e. reach z encodes
  "EE at the robot base". Its reach 0/20 rows (both FB and CPR) say nothing about the policies.
- `src/latent_search/so101_latent_search.py:538` resets once (unseeded goal) before
  `reward` baseline inference, then `eval_z` (`:553`) evaluates that fixed z on
  `reset(seed=1000+ep)` episodes with *different* goals. R5/pre-R5 reach comparisons are
  therefore "best fixed compromise z" numbers, biased against the production baseline.

Lift is much less affected (goal xy = the forced slot's cube xy; only goal height varies
±0.025 m). Fix direction: per-episode z inference for the reward baseline; for searched
methods, either search per-episode-goal costs on the eval goals or restrict claims to lift.

### C4. Production lift inference reward is height-only with a fixed target

`src/environment.py:491-537`: `exp(−10·|active_cube_zrel − 0.22|)` × slot mask.
Smoke (`smoke_rewards.py` B): moving the cube +0.9 m in xy changes reward **not at all**
(1.000); legitimate per-episode goals (start 0.01 + lift U[0.18,0.23], `:727-729`) at
0.19/0.24 score only 0.74/0.82. The slot mask also zeroes ≈80% of any pooled-buffer sample.
The focus-aware cube selection itself is correct (predecessor smoke passes).

Effect: production `z_reward` for lift is a fuzzy "any cube at ≈0.22 m in this slot" latent.
Part of why searched `reward`/`hold` costs beat it is simply that they use real per-episode
goals. Fix direction: derive the FB reward from the episode's own goal height (store it in
the buffer) and include xy/grip terms — or drop closed-form inference in favour of the
single-z searches above.

### C5. Lift "success"/`hold` predicates are z-only (xy-blind)

`hold_signal(strict=True)` (`so101_latent_search.py:289-290`) and the probe predicate check
only cube height vs goal height. Smoke C: cube at goal height but +0.25 m in x →
soft=1.000, strict=1.0, `‖cube−goal‖=0.25 m`. The dense reward's precision term *is*
xyz-based (`environment.py:545,599`), so reward, `hold`, and probe-success are three
different task definitions. Any success rate quoted for lift should state which one it used;
`hold`-cost optimisations inherit this blindness.

### C6. Align cost: goal-blind and saturated where it matters

`1 − mean cos(B(s),B(g))` on 65-d obs cannot see the goal (same missing-goal issue as C3)
and stops ranking returns below ≈0.05 (R5: corr(align, success) on lift ≈ −0.09/−0.04;
corr(align, reward) ≈ −0.62/−0.71). Paired results above: single×align is the only searched
variant worse than doing nothing. Keep align only as a coarse sanity diagnostic (e.g. >0.15).

---

## Medium findings

- **M1. Expert rollouts seed after reset** (`temp/fb_cpr_train.py:183-184`): `env.reset()` →
  `env.seed(seed+attempts)` re-resets, but the first policy action uses the pre-seed obs and
  `fb_seq[0]`/`physics[0]` come from the post-seed state. Bounded (1 step/episode) but it is
  the measured frame-0 obs/physics mismatch that latent search had to work around with
  `select_start_mode`. Fix: seed before reset.
- **M2. SB3 `best_model` selected on a fresh VecNormalize** (`src/train.py:301,359-371`):
  with `LOAD_CHECKPOINT=False`, the EvalCallback env normalizes with identity stats while the
  policy trained on normalized obs — TB `eval/mean_reward` and `best_model.zip` are not
  comparable to anything. Final `evaluate()` (loads stats, `:430`) and the raw `fb_obs`
  dataset are unaffected, which is why experts/final models are fine.
- **M3. Checkpoint/config housekeeping**: `Workspace.__init__` rewrites `<work_dir>/config.json`
  on every construction (`src/fb_train.py:339-340`, the documented probe-clobber incident);
  rolling `checkpoint/` is overwritten each save (`:424-426`) so no per-N history exists;
  `FBAgent.load` resume restores no z-buffer and (FB-CPR) no critic/discriminator optimizer
  state, so resumed segments restart Adam moments silently.
- **M4. Eval noise is unseeded end-to-end in production**: per-episode 50k-sample z inference
  (C2) gives the same weights ±250 reward swings per cell between rounds (mean |Δ|≈47).
  `so101_latent_search.baseline_zs` pins this (`:536`); `fb_train.py` does not.
- **M5. Plain FB never sees the buffer reward**: `q_loss_coef=0` (metamotivo default,
  `fb/agent.py:33`; `create_agent` doesn't set it), so the `/8`, `/2.5` target scaling in
  `load_one` is a dead path for both trainers as run; FB learns a goal-reaching successor
  measure and the task enters only through inference-time `_compute_fb_reward` (C4).

## Checked and not critical

- `load_data` action/reward +1 alignment and seam filtering (`fb_train.py:132-165`): correct;
  episode-final dropping costs ~0.5% of rows.
- Curriculum staging: lift data is 37% staged starts (hold/hoist/prehoist) / 63% default
  (`episode_ids` in NAS merged file) — by design, and the training-env curriculum did advance.
- `eval_env.close()` inside the episode loop (`fb_train.py:483`): harmless.
- `src/train_rnd.py` / 2-D arm: stale as documented in AGENTS.md; no bearing on FB results.

## Bottom line

1. Fix the discriminator negatives (C1), then retrain CPR; until then FB-vs-CPR is undecided
   and the existing CPR numbers measure a rescaled FB.
2. Change checkpoint selection and all headline metrics from dense reward to success
   predicates (C2), and stop comparing reward across tasks (USER_TODO #1 is a between-cell
   artefact, §1 above).
3. Discard reach conclusions from fixed-z probes/R5 reach rows (C3); re-measure reach with
   per-episode z inference.
4. For latent choice: production `z_reward` by default; single-z search with `reward` cost
   for reward, `hold` cost for success; drop `align` cost and per-step LSO for decisions.
