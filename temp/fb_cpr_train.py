"""
Offline FB-CPR trainer (temp/ per AGENTS.md — `src/fb_train.py` stays the plain-FB path).

What this adds over `src/fb_train.py`: a `CorrectedFBcprAgent` (subclass of metamotivo's `FBcprAgent`
with the audit-C1 discriminator-order fix — see the class below) whose `update()` requires a second
buffer, `replay_buffer["expert_slicer"]` (a `TrajectoryBuffer` of contiguous expert *observation
sequences*). Verified against `metamotivo/metamotivo/fb_cpr/agent.py:134-233`: expert sequences are only
ever passed through `encode_expert` (sequence-mean of B(next_obs)) and `update_discriminator` — **no expert
actions are used anywhere**, so the expert set is state trajectories from a goal-directed policy.

Expert source: the SB3 TQC policies this repo already trains (`models/tqc_so101_lift*.zip`,
`models/tqc_so101_reach.zip`) rolled out in their native obs space. Those policies have
`observation_space == (53,)` (measured 2026-12-05: `TQC.load('../models/tqc_so101_lift.zip')`), i.e. they
were trained with `fb_train=False`, and with `fb_train=False` the env puts the full 65-dim FB observation in
`info["fb_obs"]` on every reset/step (`src/environment.py:472-480` for lift, `:791-799` for reach). So the
policy sees exactly the distribution it was trained on while the expert buffer gets the 65-dim FB obs FB
needs. Episodes are kept only if the env's own predicates say the task succeeded (same criteria as
`temp/success_probe.py`), which is why a ~90% successful behaviour policy counts as an expert here.

Staging note: this is stage 2 of `temp/fb_prep_plan.md` (offline warm-start). The online FB-CPR rollout
loop (the paper's 60% ER_FB(tau) / 20% B(s) / 20% uniform-sphere z mixture driven by the learned actor) is
stage 3 and is NOT implemented here — `sample_mixed_z` already implements that mixture internally for the
*updates*; what's missing is collecting transitions with `agent.act` online.

    cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline \
      ../.venv/bin/python ../temp/fb_cpr_train.py \
        --dataset-root /mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/fb \
        --work-dir     /mnt/idlab-nas/users/charles/robo-arm-fbcpr/checkpoints/fb_cpr \
        --num-train-steps 4000000 --eval-every-steps 100000 --device cuda

    # CPU smoke (no GPU, tiny):
    cd src && CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl WANDB_MODE=disabled OMP_NUM_THREADS=4 \
      ../.venv/bin/python ../temp/fb_cpr_train.py --dataset-root \
      /mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/fb --work-dir /tmp/fbcpr_smoke \
      --num-train-steps 60 --eval-every-steps 30 --checkpoint-every-steps 30 --log-every-updates 20 \
      --num-eval-episodes 1 --num-inference-samples 500 --device cpu \
      --expert-episodes 2 --expert-max-attempts 6 --eval-tasks reach lift_center
"""

# ruff: noqa: E402  (sys.path shim must run before the repo's flat imports, same as src/train_rnd.py:21)

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from typing import Any, cast

import numpy as np
import torch
from tqdm import tqdm

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SRC, "src"))

from metamotivo.buffers.buffers import DictBuffer, TrajectoryBuffer  # noqa: E402
from metamotivo.fb_cpr import FBcprAgent, FBcprAgentConfig  # noqa: E402
from metamotivo.fb_cpr.model import config_from_dict  # noqa: E402
from metamotivo.nn_models import _soft_update_params, eval_mode  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

import train  # pyright: ignore[reportMissingImports]  # noqa: E402
from fb_train import (  # pyright: ignore[reportMissingImports]  # noqa: E402
    CUBE_POSITIONS,
    TrainConfig,
    Workspace,
    create_agent,
    load_data,
    set_seed_everywhere,
)

NAS_DATA = "/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    # data / buffers
    p.add_argument("--dataset-root", default=f"{NAS_DATA}/fb",
                   help="dir with <pos>/lift_merged.npz for pos in center left right farleft farright "
                        "plus reach_merged.npz (same layout src/fb_train.py expects)")
    p.add_argument("--work-dir", default=None, help="checkpoints + config.json (default: src/../models)")
    p.add_argument("--expert-dir", default=f"{NAS_DATA}/expert",
                   help="cache for rolled-out expert episodes (one npz per expert source)")
    p.add_argument("--regen-expert", action="store_true", help="ignore the expert cache and roll out again")
    # expert policy sources
    p.add_argument("--expert-algo", default="TQC", choices=["TQC", "SAC", "PPO", "CrossQ"])
    p.add_argument("--expert-model-dir", default=os.path.join(SRC, "models"),
                   help="dir holding {algo}_so101_{task}[_<pos>].zip and vec_normalize_{task}[_<pos>].pkl")
    p.add_argument("--expert-episodes", type=int, default=60,
                   help="successful episodes kept per expert source (5 lift slots + reach = 6 sources)")
    p.add_argument("--expert-max-attempts", type=int, default=200,
                   help="episode cap spent per source while hunting for that many successes")
    p.add_argument("--stochastic-expert", action="store_true",
                   help="sample actions instead of the deterministic mean (more variety in the expert "
                        "sequences); default is model.predict(deterministic=True)")
    p.add_argument("--expert-in-train-buffer", action="store_true",
                   help="also append the successful expert episodes to the FB *train* DictBuffer as extra "
                        "success-weighted data (shaped exactly like load_data()'s rows, seams dropped, reward "
                        "scaled per task). The expert_slicer TrajectoryBuffer is built either way.")
    # training
    p.add_argument("--num-train-steps", type=int, default=4_000_000, help="gradient updates")
    p.add_argument("--resume-from", default=None,
                   help="checkpoint dir to continue from (<work-dir>/checkpoint or <work-dir>/best checkpoint). "
                        "FBAgent.load restores config, weights and the f/b/actor optimizers; it does NOT restore "
                        "the CPR critic/discriminator optimizer state (FBcprAgent inherits FBAgent.load), and the "
                        "agent's z_buffer starts empty.")
    p.add_argument("--resume-step", type=int, default=0,
                   help="update count the checkpoint was written at, so eval/checkpoint cadence stays aligned")
    p.add_argument("--initial-best-avg", type=float, default=float("-inf"),
                   help="seed best-avg so a resumed run cannot overwrite a good 'best checkpoint' with its "
                        "first eval")
    # Audit R2: seed the success-based selector too, or the first eval after a resume compares against
    # -inf and overwrites a good 'success checkpoint' with the resumed (latest) weights' success.
    p.add_argument("--initial-best-success-rate", type=float, default=float("-inf"),
                   help="seed the success-checkpoint selector's primary score on resume (audit R2)")
    p.add_argument("--initial-best-success-reward", type=float, default=float("-inf"),
                   help="seed the success-checkpoint selector's reward tie-break on resume (audit R2)")
    p.add_argument("--eval-every-steps", type=int, default=100_000)
    p.add_argument("--checkpoint-every-steps", type=int, default=100_000)
    p.add_argument("--log-every-updates", type=int, default=1000)
    p.add_argument("--num-eval-episodes", type=int, default=5)
    p.add_argument("--num-inference-samples", type=int, default=50_000)
    p.add_argument("--eval-tasks", nargs="*", default=None,
                   help="default: all 6 (reach + lift_{center,left,right,farleft,farright})")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-wandb", action="store_true")
    # FB-CPR knobs worth sweeping
    p.add_argument("--seq-length", type=int, default=8,
                   help="expert sequence length; upstream default 8. L=1 makes encode_expert a single-step "
                        "B(s) and degenerates CPR")
    p.add_argument("--expert-asm-ratio", type=float, default=0.2,
                   help="fraction of z from expert encodings (metamotivo default 0 = no CPR at all)")
    p.add_argument("--train-goal-ratio", type=float, default=0.6,
                   help="fraction of z from goal encodings of train-buffer next_obs")
    p.add_argument("--reg-coeff", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=1024,
                   help="FBcprAgent rounds this up to a multiple of --seq-length")
    return p.parse_args()


# --------------------------------------------------------------------------- expert rollouts


def roll_out_expert(task: str, pos_name: str | None, model_path: str, stats_path: str, algo: str,
                    keep: int, max_attempts: int, deterministic: bool, seed: int,
                    seq_length: int) -> dict[str, Any] | None:
    """
    Roll the SB3 policy in its own obs space (fb_train=False, 53-dim lift / 35-dim reach) and keep every
    successful episode. Returns a dict with the 65-dim `info["fb_obs"]` sequence (flat (sum_T, 65) float32,
    `ep_lengths`) plus the per-step arrays needed to also inject those episodes into the FB *train* buffer
    (`--expert-in-train-buffer`): actions, physics (qpos+qvel), raw reward, dones, task/episode/cube-focus
    ids — captured with the same provenance as `src/train.py:DatasetCollector._on_step`. None if the policy
    produced no usable success.
    """
    if not os.path.exists(model_path):
        print(f"   ⚠️ no expert policy at {model_path} — skipping")
        return None

    forced_pos = -1 if task == "reach" else CUBE_POSITIONS.index(cast(str, pos_name))
    EnvClass = train.make_env_class(task)

    def make_env() -> Any:
        # fb_train=False so the policy gets the 53/35-dim obs it was trained on; the FB obs we want for
        # the expert buffer comes back in info["fb_obs"] (src/environment.py:472-480, :791-799).
        return EnvClass(reward_type="dense", control_mode="delta_end_effector", fb_train=False,
                        evaluate=True, forced_cube_pos_idx=forced_pos)

    vec = DummyVecEnv([make_env])
    if os.path.exists(stats_path):
        env = VecNormalize.load(stats_path, vec)
        env.training = False
        env.norm_reward = False
    else:
        env = vec
        print(f"   ⚠️ no VecNormalize stats at {stats_path} — the policy will see un-normalized obs")

    policy = train.get_model_class(algo).load(model_path)
    act_dim = int(np.prod(policy.action_space.shape))
    max_steps = int(vec.get_attr("max_episode_steps")[0])
    is_lift = task == "lift"

    episodes: list[dict[str, np.ndarray]] = []
    successes = attempts = 0
    for _ in range(max_attempts):
        if len(episodes) >= keep:
            break
        attempts += 1
        # Audit R7: SB3's VecEnv.seed() only STORES the seed for the NEXT reset, so seed first and reset
        # second — the stored seed then applies to THIS reset (the old order was one attempt late and
        # attempt 1 was unseeded altogether).
        env.seed(seed + attempts)  # vary the spawn / cube-focus draw between attempts
        obs = env.reset()
        base: Any = env.envs[0].unwrapped
        # VecEnv.reset() returns obs only, so seed the sequence from the env's own FB buffer: with
        # fb_train=False, _get_obs() calls _update_fb_buffer() first (src/environment.py:463), so this is
        # the observation the reset just produced.
        fb_seq: list[np.ndarray] = [np.asarray(base.fb_obs_buffer, dtype=np.float32).reshape(-1)[:65]]
        # per-step companions of fb_seq, consumed when --expert-in-train-buffer is set; same provenance as
        # DatasetCollector._on_step (src/train.py:104-141), which reads info["physics"|"task_id"|...].
        # reset() returns obs only, so take the reset-time state from the env's own _get_info().
        reset_info: dict[str, Any] = base._get_info()
        phys_seq: list[np.ndarray] = [np.asarray(reset_info["physics"], dtype=np.float32)]
        meta_seq: list[tuple[int, int, int]] = [(int(reset_info["task_id"]), int(reset_info["episode_id"]),
                                                 int(reset_info["cube_focus_idx"]))]
        # act_seq[i] / rew_seq[i] / done_seq[i] describe the transition LEAVING fb_seq[i] (FB's convention),
        # so they start empty and are padded once after the loop for the terminal state.
        act_seq: list[np.ndarray] = []
        rew_seq: list[float] = []
        done_seq: list[bool] = []
        min_goal_dist = float("inf")
        lifted_at_goal = False
        for _step in range(max_steps):
            action, _ = policy.predict(np.asarray(obs), deterministic=deterministic)
            # SB3's VecEnv API returns (obs, rewards, dones, infos); dones already means
            # terminated-or-truncated, and infos is a list with one dict per sub-env.
            obs, step_rew, dones, infos = env.step(action)
            inf = infos[0]
            fb_seq.append(np.asarray(inf["fb_obs"], dtype=np.float32).reshape(-1)[:65])
            act_seq.append(np.asarray(action[0], dtype=np.float32).reshape(-1))
            phys_seq.append(np.asarray(inf["physics"], dtype=np.float32))
            rew_seq.append(float(step_rew[0]))
            done_seq.append(bool(dones[0]))
            meta_seq.append((int(inf["task_id"]), int(inf["episode_id"]), int(inf["cube_focus_idx"])))
            if is_lift:
                cube_pos = base.data.xpos[base.target_cube_id]
                # Audit C5 success v2: lifted above start AND xyz distance to goal < 0.05 (the old
                # z-only test counted a cube at goal height anywhere horizontally as expert success).
                lifted_at_goal |= bool((cube_pos[2] - base.object_start_height > 0.05) and
                                       float(np.linalg.norm(cube_pos - base.dynamic_goal_pos)) < 0.05)
                watch = cube_pos
            else:
                watch = base.data.site_xpos[base.gripper_site_id]
            min_goal_dist = min(min_goal_dist, float(np.linalg.norm(watch - base.dynamic_goal_pos)))
            if dones[0]:
                break
        ok = lifted_at_goal if is_lift else bool(min_goal_dist < 0.05)
        successes += int(ok)
        # pad the terminal state so every per-step array has len(fb_seq) entries; its terminated flag is
        # True, which is what load_one-style seam filtering uses to drop the last row.
        act_seq.append(np.zeros(act_dim, dtype=np.float32))
        rew_seq.append(0.0)
        done_seq.append(True)
        # TrajectoryBuffer.sample draws time_idx in [0, length - seq_length - 1), so an episode must be
        # at least seq_length + 2 steps long (metamotivo/buffers/buffers.py:177-181).
        if ok and len(fb_seq) >= seq_length + 2:
            metas = np.asarray(meta_seq, dtype=np.int32)
            episodes.append({
                "observation": np.stack(fb_seq, axis=0),
                "action": np.stack(act_seq, axis=0),
                "physics": np.stack(phys_seq, axis=0),
                "reward": np.asarray(rew_seq, dtype=np.float32),
                "terminated": np.asarray(done_seq, dtype=bool),
                "task_ids": metas[:, 0], "episode_ids": metas[:, 1], "cube_focus_idxs": metas[:, 2],
            })

    env.close()
    label = f"{task}_{pos_name}" if pos_name else task
    print(f"   {label}: kept {len(episodes)}/{attempts} episodes (policy success "
          f"{100.0 * successes / max(1, attempts):.0f}%)")
    if not episodes:
        return None
    lengths = np.asarray([ep["observation"].shape[0] for ep in episodes], dtype=np.int64)
    return {
        "observations": np.concatenate([ep["observation"] for ep in episodes], axis=0).astype(np.float32),
        "ep_lengths": lengths,
        "actions": np.concatenate([ep["action"] for ep in episodes], axis=0).astype(np.float32),
        "physics": np.concatenate([ep["physics"] for ep in episodes], axis=0).astype(np.float32),
        "rewards": np.concatenate([ep["reward"] for ep in episodes], axis=0).astype(np.float32),
        "terminated": np.concatenate([ep["terminated"] for ep in episodes], axis=0),
        "task_ids": np.concatenate([ep["task_ids"] for ep in episodes], axis=0),
        "episode_ids": np.concatenate([ep["episode_ids"] for ep in episodes], axis=0),
        "cube_focus_idxs": np.concatenate([ep["cube_focus_idxs"] for ep in episodes], axis=0),
    }


# Measured on this repo's chunks (temp/fb_prep_plan.md): lift reward/step max 7.498, reach max 2.493.
# Same scales src/fb_train.py:load_data() applies to the collected datasets.
LIFT_REWARD_SCALE = 1.0 / 8.0
REACH_REWARD_SCALE = 1.0 / 2.5


def expert_train_rows(src: dict[str, Any], cube_pos_idx: int, reward_scale: float) -> dict[str, Any]:
    """
    One rolled expert set -> rows shaped exactly like src/fb_train.py:load_data() output, so they can be
    appended to the FB *train* DictBuffer (success-weighted data). Seam handling is the same rule as
    `load_one`: drop every row t whose `terminated` is True, pair t with t+1.
    """
    term = np.asarray(src["terminated"], dtype=bool)
    obs = np.asarray(src["observations"], dtype=np.float32)
    idx = np.flatnonzero(~term[:-1])

    def to_2d(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    def take(key: str, dtype: Any) -> np.ndarray:
        return np.asarray(src[key], dtype=dtype)[idx]

    return {
        "observation": obs[idx],
        "action": take("actions", np.float32),
        "physics": take("physics", np.float32),
        "task_ids": to_2d(take("task_ids", np.int32)),
        "episode_ids": to_2d(take("episode_ids", np.int32)),
        "next": {
            "observation": obs[idx + 1],
            "physics": np.asarray(src["physics"], dtype=np.float32)[idx + 1],
            "reward": to_2d(np.asarray(src["rewards"], dtype=np.float32)[idx] * reward_scale),
            "terminated": to_2d(term[idx]),
            "cube_focus_idxs": to_2d(take("cube_focus_idxs", np.int32)),
            # the slot is authoritative (same reasoning as load_one for the collected sets)
            "cube_pos_idxs": np.full((idx.shape[0], 1), cube_pos_idx, dtype=np.int32),
        },
    }


# --------------------------------------------------------------------------- buffers


def build_expert_buffer(sources: list[tuple[str, dict[str, Any]]], device: str,
                        seq_length: int) -> TrajectoryBuffer:
    """sources = [(label, rolled-set dict)] -> one TrajectoryBuffer of expert episodes."""
    episodes: list[dict[str, np.ndarray]] = []
    for label, src in sources:
        flat = src["observations"]
        lengths = src["ep_lengths"]
        offset = 0
        for length in np.asarray(lengths).tolist():
            episodes.append({"observation": flat[offset:offset + length]})
            offset += length
        print(f"      expert slice {label}: {len(lengths)} episodes, {flat.shape[0]} steps")
    if not episodes:
        raise ValueError("expert buffer is empty — FB-CPR needs at least one expert episode")
    buf = TrajectoryBuffer(capacity=len(episodes), device=device, seq_length=seq_length,
                           output_key_t=["observation"], output_key_tp1=["observation"])  # pyright: ignore[reportArgumentType]
    buf.extend(episodes)
    print(f"✅ Expert buffer ready: {len(buf)} episodes, seq_length={seq_length}")
    return buf


def expert_slot_and_scale(label: str) -> tuple[int, float]:
    """'lift_center' -> (slot index, lift scale); 'reach' -> (-1, reach scale). Labels come from main()."""
    if label.startswith("lift_"):
        return CUBE_POSITIONS.index(label[len("lift_"):]), LIFT_REWARD_SCALE
    return -1, REACH_REWARD_SCALE


class CorrectedFBcprAgent(FBcprAgent):
    """FB-CPR with the audit-C1 discriminator-order fix, in repo-owned code (no site-packages edits).

    Upstream `FBcprAgent.update` (metamotivo/fb_cpr/agent.py:163-181) calls
    `update_discriminator(expert_obs, expert_z, train_obs, train_z)` where `train_z` is still the
    train buffer's stored column — here a ZEROS placeholder (`FBcprWorkspace.init_replay_buffer`) —
    and only afterwards samples the mixed z and relabels `train_z` (`relabel_ratio=1`). Every
    discriminator negative was therefore `(train_obs, 0-vector)` vs positives
    `(expert_obs, ‖z‖=10)`, so the discriminator could saturate on `‖z‖` alone (measured: losses
    ~0.00622 / logits ~±5.09 from the first 1k updates; z-switch moves the logit 10.10, obs-switch
    0.07) and the CPR term degenerated to a constant multiple of the plain-FB actor loss.

    This override is the upstream `update` verbatim EXCEPT the ordering: the mixed z is sampled and
    the relabel mask applied BEFORE `update_discriminator`, and that same relabeled `train_z` is
    the negatives (and, unchanged, what the critic/actor/FB updates use). Positives are unchanged.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.cfg.train.relabel_ratio != 1:
            raise ValueError(
                f"relabel_ratio={self.cfg.train.relabel_ratio!r} != 1: the train buffer's stored "
                "z column is a zeros placeholder in this repo, so any un-relabeled row would "
                "silently become a (obs, zero-z) discriminator negative again (audit C1). "
                "Set relabel_ratio=1 (the library default) or store real z values."
            )

    def update(self, replay_buffer, step: int) -> dict[str, torch.Tensor]:
        expert_batch = replay_buffer["expert_slicer"].sample(self.cfg.train.batch_size)
        train_batch = replay_buffer["train"].sample(self.cfg.train.batch_size)

        train_obs, train_action, train_next_obs = (
            train_batch["observation"].to(self.device),
            train_batch["action"].to(self.device),
            train_batch["next"]["observation"].to(self.device),
        )
        discount = self.cfg.train.discount * ~train_batch["next"]["terminated"].to(self.device)
        expert_obs, expert_next_obs = (
            expert_batch["observation"].to(self.device),
            expert_batch["next"]["observation"].to(self.device),
        )

        self._model._obs_normalizer(train_obs)
        self._model._obs_normalizer(train_next_obs)

        with torch.no_grad(), eval_mode(self._model._obs_normalizer):
            train_obs, train_next_obs = (
                self._model._obs_normalizer(train_obs),
                self._model._obs_normalizer(train_next_obs),
            )
            expert_obs, expert_next_obs = (
                self._model._obs_normalizer(expert_obs),
                self._model._obs_normalizer(expert_next_obs),
            )

        torch.compiler.cudagraph_mark_step_begin()
        expert_z = self.encode_expert(next_obs=expert_next_obs)

        # --- C1 fix: sample the mixed z and relabel BEFORE the discriminator update ---
        z = self.sample_mixed_z(train_goal=train_next_obs, expert_encodings=expert_z).clone()
        self.z_buffer.add(z)
        train_z = train_batch["z"].to(self.device)
        if self.cfg.train.relabel_ratio is not None:
            mask = torch.rand((self.cfg.train.batch_size, 1), device=self.device) <= self.cfg.train.relabel_ratio
            train_z = torch.where(mask, z, train_z)

        # train the discriminator on the SAME relabeled z distribution the critic/actor use
        grad_penalty = self.cfg.train.grad_penalty_discriminator if self.cfg.train.grad_penalty_discriminator > 0 else None
        metrics = self.update_discriminator(
            expert_obs=expert_obs,
            expert_z=expert_z,
            train_obs=train_obs,
            train_z=train_z,
            grad_penalty=grad_penalty,
        )

        q_loss_coef = self.cfg.train.q_loss_coef if self.cfg.train.q_loss_coef > 0 else None
        clip_grad_norm = self.cfg.train.clip_grad_norm if self.cfg.train.clip_grad_norm > 0 else None

        metrics.update(
            self.update_fb(
                obs=train_obs,
                action=train_action,
                discount=discount,
                next_obs=train_next_obs,
                goal=train_next_obs,
                z=train_z,
                q_loss_coef=q_loss_coef,
                clip_grad_norm=clip_grad_norm,
            )
        )
        metrics.update(
            self.update_critic(
                obs=train_obs,
                action=train_action,
                discount=discount,
                next_obs=train_next_obs,
                z=train_z,
            )
        )
        metrics.update(
            self.update_actor(
                obs=train_obs,
                action=train_action,
                z=train_z,
                clip_grad_norm=clip_grad_norm,
            )
        )

        with torch.no_grad():
            _soft_update_params(
                self._forward_map_paramlist,
                self._target_forward_map_paramlist,
                self.cfg.train.fb_target_tau,
            )
            _soft_update_params(
                self._backward_map_paramlist,
                self._target_backward_map_paramlist,
                self.cfg.train.fb_target_tau,
            )
            _soft_update_params(
                self._critic_map_paramlist,
                self._target_critic_map_paramlist,
                self.cfg.train.critic_target_tau,
            )

        return metrics


class FBcprWorkspace(Workspace):
    """Workspace with an FBcprAgent and a two-buffer replay dict ('train' + 'expert_slicer')."""

    def __init__(self, cfg: TrainConfig, agent_cfg: FBcprAgentConfig, expert_sources: list,
                 expert_in_train_buffer: bool = False, resume_from: str | None = None) -> None:
        super().__init__(cfg, agent_cfg=agent_cfg)  # type: ignore[arg-type]
        # Workspace.__init__ constructs an FBAgent from the config; the FB-CPR config is a superset, so
        # rebuild the same networks as an FBcprAgent and drop the throwaway one. Resume deliberately does NOT
        # go through TrainConfig.resume_from here: the parent would call FBAgent.load on an FB-CPR checkpoint,
        # and FBAgent(**FBcprAgentConfig-dict) raises on the critic/discriminator keys.
        if resume_from:
            print(f"⏩ Resuming FB-CPR agent from {resume_from} at update {cfg.resume_step}")
            self.agent = CorrectedFBcprAgent.load(resume_from, device=agent_cfg.model.device)
        else:
            self.agent = CorrectedFBcprAgent(**dataclasses.asdict(agent_cfg))
        self.expert_sources = expert_sources
        self.expert_in_train_buffer = expert_in_train_buffer

    def init_replay_buffer(self) -> None:
        print("⏳ Initializing Replay Buffer...")
        data = load_data(self.cfg.dataset_root)
        if data is None:
            raise ValueError(f"No merged dataset under {self.cfg.dataset_root} — see temp/fb_prep_plan.md")
        n = data["observation"].shape[0]
        z_dim = int(self.agent.cfg.model.archi.z_dim)

        # CorrectedFBcprAgent.update reads train_batch["z"] only as the mask's fallback. Its
        # __init__ asserts relabel_ratio == 1, so every row's z is replaced by a freshly sampled
        # mixed z BEFORE the discriminator sees it (audit C1) and these zeros are a shape
        # placeholder only — but they cost n * z_dim * 4 bytes of buffer memory.
        data["z"] = np.zeros((n, z_dim), dtype=np.float32)

        expert_rows: list[dict[str, Any]] = []
        n_expert = 0
        if self.expert_in_train_buffer:
            physics_dim, act_dim = int(data["physics"].shape[1]), int(data["action"].shape[1])
            for label, src in self.expert_sources:
                if "actions" not in src:
                    print(f"   ⚠️ {label}: expert cache holds no action/physics arrays — leaving it out of the "
                          f"train buffer (re-run with --regen-expert to refresh the cache)")
                    continue
                slot, scale = expert_slot_and_scale(label)
                rows = expert_train_rows(src, cube_pos_idx=slot, reward_scale=scale)
                if rows["physics"].shape[1] != physics_dim or rows["action"].shape[1] != act_dim:
                    raise ValueError(f"{label}: expert physics/action dims "
                                     f"{rows['physics'].shape[1]}/{rows['action'].shape[1]} != dataset "
                                     f"{physics_dim}/{act_dim}")
                rows["z"] = np.zeros((rows["observation"].shape[0], z_dim), dtype=np.float32)
                expert_rows.append(rows)
                n_expert += int(rows["observation"].shape[0])
            print(f"🧪 --expert-in-train-buffer: +{n_expert} successful-expert transitions "
                  f"({100.0 * n_expert / max(1, n):.2f}% on top of the {n} collected ones)")

        self.replay_buffer = {
            "train": DictBuffer(capacity=n + n_expert, device=self.agent.device),
            "expert_slicer": build_expert_buffer(self.expert_sources, device=self.agent.device,
                                                 seq_length=self.agent.cfg.model.seq_length),
        }
        self.replay_buffer["train"].extend(data)
        for rows in expert_rows:
            self.replay_buffer["train"].extend(rows)
        del data, expert_rows
        print(f"✅ Buffer ready with {n + n_expert} transitions.")

    def train_offline(self) -> None:
        self.init_replay_buffer()
        total_metrics = None
        n_since_log = 0
        fps_start = time.time()
        start = int(self.cfg.resume_step)
        last = start + int(self.cfg.num_train_steps)
        print(f"\n🚀 FB-CPR training for {self.cfg.num_train_steps} updates (update axis {start}..{last})...")
        for t in tqdm(range(start, last)):
            if t % self.cfg.eval_every_steps == 0:
                self.eval(t)
            metrics = self.agent.update(self.replay_buffer, t)
            if total_metrics is None:
                total_metrics = {k: metrics[k].clone() for k in metrics}
            else:
                total_metrics = {k: total_metrics[k] + metrics[k] for k in metrics}
            n_since_log += 1
            if t % self.cfg.log_every_updates == 0:
                # Same divisor fix as src/fb_train.py: the upstream `(1 if t == 0 else log_every_updates)` never
                # fires on a resumed run, so the dict printed at t == resume_step divided one update by 1000.
                m: dict[str, Any] = {}
                for k in sorted(total_metrics):
                    m[k] = np.round((total_metrics[k] / max(1, n_since_log)).mean().item(), 6)
                m["duration"] = time.time() - self.start_time
                m["FPS"] = max(1, n_since_log) / (time.time() - fps_start)
                print(m)
                total_metrics = None
                n_since_log = 0
                fps_start = time.time()
            if t % self.cfg.checkpoint_every_steps == 0:
                self.agent.save(str(self.work_dir / "checkpoint"))
        self.eval(last)
        self.agent.save(str(self.work_dir / "checkpoint"))


def main() -> None:
    args = parse_args()
    if args.resume_from and args.initial_best_success_rate == float("-inf"):
        print("⚠️ resuming without --initial-best-success-rate: the first eval may overwrite "
              "'success checkpoint' with the resumed weights' success (audit R2). Pass the previous "
              "run's best success rate/reward to protect it.")

    # env dims for the agent config (fb_train=True -> the 65-dim FB space the buffer stores)
    dims_env = train.SO101ReachEnv(fb_train=True, evaluate=True, control_mode="delta_end_effector")
    obs_dim = int(dims_env.observation_space.shape[0])  # pyright: ignore[reportOptionalMemberAccess]
    act_dim = int(dims_env.action_space.shape[0])  # pyright: ignore[reportOptionalMemberAccess]
    dims_env.close()

    fb_cfg = create_agent(observation_dim=obs_dim, action_dim=act_dim, device=args.device,
                          compile=False, cudagraphs=False)
    # config_from_dict merges our FB settings into the FB-CPR dataclass, whose extra fields
    # (critic/discriminator archi, lr_discriminator, reg_coeff, ...) keep their library defaults.
    cpr_cfg: FBcprAgentConfig = config_from_dict(dataclasses.asdict(fb_cfg), FBcprAgentConfig)  # type: ignore[assignment]
    cpr_cfg.model.seq_length = args.seq_length
    cpr_cfg.train.batch_size = args.batch_size
    cpr_cfg.train.expert_asm_ratio = args.expert_asm_ratio
    cpr_cfg.train.train_goal_ratio = args.train_goal_ratio
    cpr_cfg.train.reg_coeff = args.reg_coeff
    if cpr_cfg.train.relabel_ratio != 1:
        raise SystemExit(
            f"relabel_ratio={cpr_cfg.train.relabel_ratio!r} != 1: refusing to start — the train "
            "buffer stores zero z placeholders, so un-relabeled rows would silently become "
            "(obs, zero-z) discriminator negatives again (audit C1). Set relabel_ratio=1."
        )
    if args.expert_asm_ratio <= 0:
        print("⚠️ expert_asm_ratio <= 0: FBcprAgent still trains the discriminator/CPR term but no expert z "
              "is ever sampled — that is the library default and effectively disables CPR.")
    z_frac = 1.0 - args.expert_asm_ratio - args.train_goal_ratio
    print(f"z mixture per update: expert {args.expert_asm_ratio:.2f} / goal {args.train_goal_ratio:.2f} "
          f"/ uniform {z_frac:.2f}  |  batch {cpr_cfg.train.batch_size}  seq_length {cpr_cfg.model.seq_length}")

    # ---- expert episodes (cached per source)
    # Audit R7 (optional half): seed the global RNGs BEFORE the expert loop so any unseeded draw during
    # roll_out_expert is reproducible from --seed (Workspace re-seeds again before training, unchanged).
    set_seed_everywhere(args.seed)
    try:
        os.makedirs(args.expert_dir, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"cannot create expert cache dir {args.expert_dir}: {exc}") from exc

    sources: list[tuple[str, dict[str, Any]]] = []
    specs: list[tuple[str, str | None]] = [("lift", pos) for pos in CUBE_POSITIONS] + [("reach", None)]
    for task, pos_name in specs:
        suffix = f"_{pos_name}" if pos_name else ""
        cache = os.path.join(args.expert_dir, f"expert_{task}{suffix}.npz")
        # Resolve ONE stem and use it for both the policy and its VecNormalize stats: a per-position
        # .zip always pairs with vec_normalize_<stem>.pkl, and loading a policy against missing stats
        # silently feeds it un-normalized obs (measured: 0/3 successes, 0% expert success).
        candidates = [f"{task}{suffix}", task] if task == "lift" else [task]
        stem = next((n for n in candidates
                     if os.path.exists(os.path.join(args.expert_model_dir,
                                                    f"{args.expert_algo.lower()}_so101_{n}.zip"))), None)
        if stem is None:
            print(f"   ⚠️ no {args.expert_algo.lower()}_so101_{candidates[0]}.zip in {args.expert_model_dir} — skipping")
            continue
        if stem != f"{task}{suffix}":
            print(f"   ℹ️ no per-position model for {pos_name}; using {args.expert_algo.lower()}_so101_{stem}.zip")
        model_path = os.path.join(args.expert_model_dir, f"{args.expert_algo.lower()}_so101_{stem}.zip")
        stats_path = os.path.join(args.expert_model_dir, f"vec_normalize_{stem}.pkl")

        if os.path.exists(cache) and not args.regen_expert:
            with np.load(cache) as raw:
                src = {k: raw[k] for k in raw.files}
                sources.append((f"{task}{suffix}", src))
                stale = "" if "actions" in src else "  (old cache: no action/physics — --regen-expert to refresh)"
                print(f"   💾 cached expert set {os.path.basename(cache)}: {len(src['ep_lengths'])} episodes{stale}")
            continue
        rolled = roll_out_expert(task=task, pos_name=pos_name, model_path=model_path, stats_path=stats_path,
                                 algo=args.expert_algo, keep=args.expert_episodes,
                                 max_attempts=args.expert_max_attempts,
                                 deterministic=not args.stochastic_expert, seed=args.seed,
                                 seq_length=args.seq_length)
        if rolled is None:
            continue
        sources.append((f"{task}{suffix}", rolled))
        try:
            np.savez_compressed(cache, **rolled)
            print(f"   💾 wrote {cache}")
        except OSError as exc:
            print(f"   ⚠️ could not cache {cache}: {exc}")

    if not sources:
        raise ValueError("no expert episodes collected — check --expert-model-dir / --expert-episodes")

    # ---- workspace
    cfg = TrainConfig(
        dataset_root=args.dataset_root, seed=args.seed, num_train_steps=args.num_train_steps,
        work_dir=args.work_dir or os.path.join(SRC, "models", "fb_cpr"),
        log_dir=os.path.join(SRC, "logs"), log_every_updates=args.log_every_updates,
        checkpoint_every_steps=args.checkpoint_every_steps, num_eval_episodes=args.num_eval_episodes,
        num_inference_samples=args.num_inference_samples, eval_every_steps=args.eval_every_steps,
        eval_tasks=args.eval_tasks or ["reach"] + [f"lift_{p}" for p in CUBE_POSITIONS],
        compile=False, cudagraphs=False, device=args.device, use_wandb=args.use_wandb,
        # resume_from stays None on purpose (see FBcprWorkspace.__init__); the agent is loaded by the subclass.
        resume_from=None, resume_step=args.resume_step,
        initial_best_avg_reward=args.initial_best_avg,
        # Audit R2: seed the success selector as well as the reward selector on resume.
        initial_best_success_rate=args.initial_best_success_rate,
        initial_best_success_reward=args.initial_best_success_reward,
    )
    set_seed_everywhere(args.seed)
    ws = FBcprWorkspace(cfg, agent_cfg=cpr_cfg, expert_sources=sources,
                        expert_in_train_buffer=args.expert_in_train_buffer, resume_from=args.resume_from)
    ws.train()


if __name__ == "__main__":
    main()
