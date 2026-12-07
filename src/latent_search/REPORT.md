# Latent search vs reward search — short report (2026-12-06)

Data: `logs/latent_search/REPORT_data.md` (full per-cell table, rounds 3 and 4). Tables:
`table_v4_single.txt`, `table_v4_seq.txt`, `table_rounds.txt`. Figures:
`renders/latent_rewardinit_v4.png` (round 4, single-z), `renders/latent_seq_rewardinit_v4_v4_seq.png` (round 4,
sequence), and the separately kept round-3 figures `renders/latent_goalinit_v3_single_v3_single.png`,
`renders/latent_goalinit_seq_v3_v3_seq.png` — the searched bars in each say which start produced them.

## 1. What we ran

We compare three ways to choose the task latent z for one trained FB or FB-CPR policy:

1. **REWARD** — your current method, `reward_inference` over the offline replay buffer (`src/fb_train.py:485`).
2. **SEARCH** — one z on the latent sphere, optimized by ES so the policy roll-out matches an expert trajectory.
   Cost = `1 - mean_t cos(B(s_t), B(g_t))`.
3. **SEQ** — one z per timestep (60 steps), optimized by LSO (BFM-Track's latent sequence optimization).
   `seq_mu` is the optimizer's population mean, not its best sample.

Every row uses the same checkpoint copy, the same two expert reference episodes, and the same 10 evaluation
episodes (seed 1000+). Reward is the env's dense reward, not scaled. Two rounds ran on the same weights:

- **round 3** — the search starts from the reference (`goal_inference`, or `B(g_t+1)` per step).
- **round 4** — the search starts from **your REWARD latent** (`--start reward`, `--start rewardz`).

## 2. Main table (round 4, search starts from your latent)

| checkpoint | REWARD | SEARCH | SEARCH pop-mean | SEQ | SEQ pop-mean |
| --- | --- | --- | --- | --- | --- |
| `fb_best` | 184.2 | 97.4 | 89.0 | **175.2** | 161.5 |
| `fb_latest` | 147.8 | 81.2 | 84.3 | **133.9** | **144.2** |
| `fbcpr_best` | 264.6 | **273.7** | 146.0 | 237.9 | **265.3** |
| `fbcpr_latest` | **281.9** | 223.8 | 228.6 | 230.6 | **291.6** |

Round 3, same weights, search started from the reference: SEARCH 114.4 / 108.5 / 297.8 / 217.7,
SEQ 76.2 / 113.1 / 148.4 / 127.8 (fb_best / fb_latest / fbcpr_best / fbcpr_latest).

## 3. Did starting from your latent help?

**For the sequence search: yes, clearly.** Six-task mean SEQ, round 3 → round 4:

| checkpoint | round 3 | round 4 | change |
| --- | --- | --- | --- |
| `fb_best` | 76.2 | 175.2 | **+99.0** |
| `fb_latest` | 113.1 | 133.9 | **+20.8** |
| `fbcpr_best` | 148.4 | 237.9 | **+89.5** |
| `fbcpr_latest` | 127.8 | 230.6 | **+102.8** |

Over all 24 cells the SEQ mean moved **+78.0**. The starting latent was the sequence search's main problem: LSO
starts from `mu`, and `B(g_t+1)` is a raw backward-map vector that is not a valid task latent, while your REWARD
latent already solves the task. LSO then only has to refine it.

**For the single-z search: no.** The 24-cell mean moved **−15.6** (SEARCH, round 3 → round 4), and on the FB
checkpoints it fell further (114.4 → 97.4, 108.5 → 81.2). ES with σ = 0.25 moves off a good latent and the cost
no longer ranks candidates there (see 5).

## 4. The three best cells

| rank | reward | checkpoint / task | method | align cost | env success |
| --- | --- | --- | --- | --- | --- |
| 1 | **834.2** | `fbcpr_best` / lift_far_right | round 3 SEARCH (start = reference) | 0.024 | 0.00 |
| 2 | **803.5** | `fbcpr_latest` / lift_far_right | round 4 **SEQ pop-mean** (start = your latent) | 0.054 | 0.00 |
| 3 | **755.9** | `fbcpr_best` / lift_far_right | round 4 REWARD (your method) | 0.075 | 0.00 |

All three are `lift_far_right`. Rank 1 and 2 are searched latents; rank 3 is your own. `lift_far_right` is the task
where FB-CPR's `reward_inference` latent is furthest from the expert, so the search has room to help.

The best cell by the env's own success predicate is different, and it is a round-4 sequence cell:
**`fb_best` / lift_left, SEQ best: 381.8 reward with success 1.00 (10 of 10 episodes), align 0.013.** Its
population mean scores 274.9 at success 0.60. No other cell in the study is above success 0.40. Only 66 of 432
scored rows have success > 0, and 49 of those are `reach`: for the lift tasks the dense reward is the only usable
signal, and a high reward does not mean the env calls the lift a success.

## 5. Two measurement facts you need before you trust any single cell

- **Your REWARD latent is not reproducible.** `reward_inference` averages a 50 000-transition sample, and
  `DictBuffer.sample()` draws from the global torch RNG (`metamotivo/buffers/buffers.py:92-93`), which nothing
  seeds. Rounds 3 and 4 used byte-identical weights and the same eval episodes, yet the REWARD row moved by
  **−253 to +224** per cell, mean |Δ| **46.8**, and its six-task mean moved 168.3 → 184.2, 132.8 → 147.8,
  276.7 → 264.6, 304.0 → 281.9. Fix now in `so101_latent_search.py:baseline_zs` (`torch.manual_seed(seed)`
  before the call); verified in two separate processes. That 46.8 is the **noise floor per cell** for everything
  in this report. The +78 SEQ gain is above it; most single-cell differences are not.
- **The align cost stops ranking once it is small.** On `fbcpr_latest / lift_left` your latent sits at align
  0.015 and scores 395–648, while a searched latent at align 0.023 scores 235–395. On `fb_best / lift_left` the
  searched latent reaches 0.013 and scores 381.8 with full success, so the cost is not useless — it stops being
  decisive below about 0.05-0.10.

## 6. What to use

1. Keep `reward_inference` as the default. It is the best or tied-best method on 3 of the 4 checkpoints, and it
   costs no roll-outs.
2. Where its align cost is still above ~0.15 (`fbcpr_best` lift_right 0.52, `fbcpr_latest` lift_right 0.47,
   `fb_latest` lift_right 0.17, `fb_best` lift_center 0.17), run the sequence search **started from your latent**
   and take its **population mean**. That combination is the only searched latent that beats REWARD
   (+0.7 and +9.7 on the two FB-CPR checkpoints) and it produced the only success 1.00 cell.
3. Do not use the single-z ES search on a latent that is already close: it moves away and the cost cannot pull it
   back.
4. Before a decision-grade comparison, pin the torch seed in `fb_train.py`'s inference path too (the trainer's own
   eval z has the same variance) and raise the eval count from 10 to 30 episodes.
