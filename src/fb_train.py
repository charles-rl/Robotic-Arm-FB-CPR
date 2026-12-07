# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree

from __future__ import annotations
from typing import cast
import torch

EVAL = False
DEBUG = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.set_float32_matmul_precision("high")

import numpy as np
import dataclasses
from metamotivo.buffers.buffers import DictBuffer
from metamotivo.fb import FBAgent, FBAgentConfig
from metamotivo.nn_models import eval_mode
from tqdm import tqdm
import time
import random
from pathlib import Path
import wandb
import json
import tyro
import imageio

# Import your environment classes to get dimensions later
from environment import SO101LiftEnv, SO101ReachEnv

def create_agent(
    observation_dim: int,
    action_dim: int,
    device="cpu",
    compile=False,
    cudagraphs=False,
) -> FBAgentConfig:
    agent_config = FBAgentConfig()
    agent_config.model.obs_dim = observation_dim
    agent_config.model.action_dim = action_dim  # number integer
    agent_config.model.device = device
    agent_config.model.norm_obs = False  # matches metamotivo/examples/fb_train_dmc.py:58; the 65-dim fb_obs is
    # already bounded (joint angles, normalized cube/ee offsets), so a second internal normalizer is redundant.
    agent_config.model.seq_length = 1  # consider sequence length of 3 because grip force is unstable
    agent_config.train.batch_size = 1024
    # archi — deliberately identical to the reference driver fb_train_dmc.py:62-73. The previous values
    # (f 512 x 3 hidden layers, actor 512 x 2, b 512) were never validated against the reference; a 2.1M-update
    # run with them left the FB identity unfit (fb_offdiag ~5e3 with RMS off-diagonal residual ~1e2 against
    # M1 ~1.2e2). See temp/fb_prep_plan.md §I and the archived partial run on the NAS at
    # checkpoints/fb_offline_g99_partial2.1M.
    agent_config.model.archi.z_dim = 100
    agent_config.model.archi.b.norm = True
    agent_config.model.archi.norm_z = True
    agent_config.model.archi.b.hidden_dim = 256
    agent_config.model.archi.b.hidden_layers = 2
    agent_config.model.archi.f.hidden_dim = 1024
    agent_config.model.archi.f.hidden_layers = 1
    agent_config.model.archi.actor.hidden_dim = 1024
    agent_config.model.archi.actor.hidden_layers = 1
    # optim default
    agent_config.train.lr_f = 1e-4
    # 1e-6 for lr_b/lr_actor left the backward map and the goal-conditioned actor essentially frozen over
    # 4M updates; the FB reference uses 1e-4 for all three optimizers.
    agent_config.train.lr_b = 1e-4
    agent_config.train.lr_actor = 1e-4
    agent_config.train.ortho_coef = 1.0
    agent_config.train.train_goal_ratio = 0.5

    # changed because fb loss explodes
    agent_config.train.fb_pessimism_penalty = 0.0
    agent_config.train.actor_pessimism_penalty = 0.5

    # The reference uses discount 0.98 for every domain except pointmass (0.99). gamma also sets the natural
    # scale of M (1/(1-gamma) = 50 vs 100), which is what the off-diagonal FB penalty has to fit.
    agent_config.train.discount = 0.98
    agent_config.compile = compile
    agent_config.cudagraphs = cudagraphs

    return agent_config


CUBE_POSITIONS = ["center", "left", "right", "farleft", "farright"]
CUBE_POSITION_IDX = {name: i for i, name in enumerate(CUBE_POSITIONS)}


def resolve_target_pos_idx(task_parts: list[str]) -> int:
    """
    Map an eval task name to the cube slot it means: 'lift_far_left' -> 3, 'lift' -> -1 (any slot).

    Used by BOTH the eval env's `forced_cube_pos_idx` and `reward_inference`'s `target_pos_idx`. The
    inline if/elif chain that used to live in `Workspace.eval` tested "left" before "farleft", so
    lift_far_left / lift_far_right simulated slot 1/2 while being scored against slot 3/4 — a real
    mis-measurement now that each slot has its own dataset. Unknown names raise instead of silently
    becoming -1.
    """
    pos_name = "".join(task_parts[1:])
    if pos_name == "":
        return -1
    if pos_name not in CUBE_POSITION_IDX:
        raise ValueError(f"Unknown lift position {pos_name!r}: expected one of {sorted(CUBE_POSITION_IDX)}")
    return CUBE_POSITION_IDX[pos_name]


def load_data(dataset_path):
    print(f"🔄 Loading data from: {dataset_path}")

    def to_2d(arr):
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        return arr

    def load_one(path: str, reward_scale: float, cube_pos_idx: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        One merged npz -> (arrays at t, arrays at t+1) with episode seams removed.

        A seam is a stored row t whose `terminated` flag is True: pairing it with row t+1 would join two
        different episodes — and inside a *merged* file also two different chunk files, since
        `merge_chunks.py` concatenates chunk_0..chunk_n and `chunk_id` restarts at 0 in every collector
        process (`src/train.py:153`). Upstream drops exactly these at collection time
        (`metamotivo/examples/fbcpr_train_humenv.py:296`, `indexes = ~done`). Measured on this repo's
        chunks, `terminated` is True every `max_episode_steps` (reach 100, lift 200) and the 50k-step chunk
        boundaries land on episode ends, so this one mask removes both kinds of seam. Note `episode_ids`
        is NOT an episode counter here (it carries the lift curriculum stage, `src/environment.py:658-691`)
        and must not be used for this.
        """
        raw_data = np.load(path)
        if "terminated" not in raw_data.files:
            raise ValueError(f"{path}: no 'terminated' key — cannot drop episode seams")
        idx = np.flatnonzero(~raw_data["terminated"][:-1].astype(bool))
        # ACTION/REWARD ALIGNMENT (fixed 2026-12-05). `src/train.py:DatasetCollector._on_step` writes, inside
        # one env.step(a_t), `info["fb_obs"]`/`info["physics"]` (the state AFTER a_t) and `actions[i]` = a_t.
        # So stored row t is (s_{t+1}, a_t, r(s_t,a_t)) and pairing row t with row t+1 gives the state pair
        # (s_{t+1}, s_{t+2}) whose acting action is a_{t+1}, not a_t. Reading action[idx]/reward[idx] handed
        # FB an action and reward one step behind the state pair. Evidence on a live 50k chunk: per-joint
        # max |corr(qpos[t+1]-qpos[t], a)| = 0.335 with action[t+1] vs 0.186 with action[t]. idx+1 always
        # exists: the seam mask drops every row whose terminated flag is True, and idx <= N-2.
        # `terminated` is deliberately NOT shifted: under the +1 convention the last transition of an episode
        # would land on a truncated (time-limit) state and be marked terminal, which would cut FB's
        # bootstrapping on episodes that were merely cut off. Upstream drops those transitions instead
        # (metamotivo/examples/fbcpr_train_humenv.py:296), so this stays all-False by construction.
        t_part = {
            "observation": raw_data["observation"][idx].astype(np.float32),
            "action": raw_data["action"][idx + 1].astype(np.float32),
            "physics": raw_data["physics"][idx].astype(np.float32),
            "task_ids": to_2d(raw_data["task_ids"][idx]).astype(np.int32),
            "episode_ids": to_2d(raw_data["episode_ids"][idx]).astype(np.int32),
        }
        next_part = {
            "observation": raw_data["observation"][idx + 1].astype(np.float32),
            "physics": raw_data["physics"][idx + 1].astype(np.float32),
            "reward": to_2d(raw_data["reward"][idx + 1] * reward_scale).astype(np.float32),
            # all-False by construction: transitions whose t is an episode end were dropped above
            "terminated": to_2d(raw_data["terminated"][idx]).astype(bool),
        }
        if "cube_focus_idxs" in raw_data.files:
            next_part["cube_focus_idxs"] = to_2d(raw_data["cube_focus_idxs"][idx + 1]).astype(np.int32)
        else:
            next_part["cube_focus_idxs"] = np.zeros_like(t_part["task_ids"]).astype(np.int32)
        # The merged file's own cube_pos_idxs is -1 for a randomised collection, so the dataset's
        # directory name is authoritative for which slot these transitions came from.
        next_part["cube_pos_idxs"] = np.full((idx.shape[0], 1), cube_pos_idx, dtype=np.int32)
        return t_part, next_part

    # Initialize storage as LISTS of Arrays. We append whole chunks here, then concatenate once.
    storage_lists = {
        "observation": [],
        "action": [],
        "physics": [],
        "task_ids": [],
        "episode_ids": [],
        "next": {
            "reward": [],
            "observation": [],
            "physics": [],
            "terminated": [],
            "cube_focus_idxs": [],
            "cube_pos_idxs": [],
        }
    }

    lift_reward_scale = 1.0 / 8.0    # measured on a 2026-12-05 lift chunk: reward/step max 7.498 -> 0.94
    reach_reward_scale = 1.0 / 2.5   # measured on reach chunks: reward/step max 2.493 -> 0.997

    def append_part(path: str, reward_scale: float, cube_pos_idx: int, label: str) -> int:
        t_part, next_part = load_one(path, reward_scale, cube_pos_idx)
        for key, arr in t_part.items():
            storage_lists[key].append(arr)
        for key, arr in next_part.items():
            storage_lists["next"][key].append(arr)
        n = t_part["observation"].shape[0]
        print(f"      -> {label}: {n} transitions after seam filtering")
        return n

    loaded: list[tuple[str, int]] = []

    # --- 1. Load Lift Datasets ---
    for cube_pos_idx, cube_dir in enumerate(CUBE_POSITIONS):
        path = f"{dataset_path}/{cube_dir}/lift_merged.npz"
        if not Path(path).exists():
            print(f"   ⚠️ SKIPPING missing path: {path}")
            continue
        print(f"   📂 Reading {cube_dir}...")
        loaded.append((cube_dir, append_part(path, lift_reward_scale, cube_pos_idx, f"lift/{cube_dir}")))

    # --- 2. Load Reach Dataset ---
    reach_path = f"{dataset_path}/reach_merged.npz"
    if Path(reach_path).exists():
        print(f"   📂 Reading reach...")
        loaded.append(("reach", append_part(reach_path, reach_reward_scale, -1, "reach")))
    else:
        print(f"   ⚠️ SKIPPING Reach dataset (not found): {reach_path}")

    if not loaded:
        print(f"❌ No datasets found under {dataset_path}")
        return None

    missing = len(CUBE_POSITIONS) - sum(1 for name, _ in loaded if name != "reach")
    if missing:
        print(f"   ⚠️ {missing} of {len(CUBE_POSITIONS)} lift position sets are missing — lift eval tasks for "
              f"those slots will be scored on the slots that did load (pos_mask zeroes everything else).")

    print("🧩 Concatenating arrays (this might take a moment)...")

    # --- 3. Final Structure ---
    final_storage = {
        "observation": None, "action": None, "physics": None, "task_ids": None, "episode_ids": None,
        "next": {}
    }

    # Concatenate Top Level
    for key in ["observation", "action", "physics", "task_ids", "episode_ids"]:
        if len(storage_lists[key]) > 0:
            final_storage[key] = np.concatenate(storage_lists[key], axis=0)
        else:
            print(f"❌ Error: No data found for key {key}")
            return None

    # Concatenate Next Level
    for key in ["reward", "observation", "physics", "terminated", "cube_focus_idxs", "cube_pos_idxs"]:
        if len(storage_lists["next"][key]) > 0:
            final_storage["next"][key] = np.concatenate(storage_lists["next"][key], axis=0)

    print("✅ Combined Data loaded successfully.")
    print(f"   Total Transitions: {final_storage['observation'].shape[0]}")
    return final_storage


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def is_better_success(success_rate: float, reward: float, best_success_rate: float, best_reward: float) -> bool:
    """Audit C2 selection rule: primary = mean success rate across tasks (each task equal weight,
    dense reward only as tie-break). A high-reward / zero-success checkpoint (the farmable lift
    dense reward reaches ~800/step-band without lifting the cube) must not beat a succeeding one.
    """
    if success_rate != best_success_rate:
        return success_rate > best_success_rate
    return reward > best_reward


@dataclasses.dataclass
class TrainConfig:
    dataset_root: str = "../../../fb_data"
    seed: int = 0
    domain_name: str = "so101"
    task_name: str | None = None
    dataset_expl_agent: str = "tqc"
    num_train_steps: int = 4_000_000
    load_n_episodes: int = 5_000
    log_every_updates: int = 1000
    work_dir: str | None = "../models"
    log_dir: str | None = "../logs"

    checkpoint_every_steps: int = 100_000

    # Resume support (added 2026-12-06: both FB runs died when the local disk filled). `FBAgent.load`
    # (metamotivo/metamotivo/fb/agent.py:315-329) restores config, model weights (safetensors) AND all three
    # optimizers, so this is a real continuation. `resume_step` must be the update count the checkpoint was
    # written at, otherwise eval/checkpoint cadence and the wandb step axis restart from 0.
    resume_from: str | None = None
    resume_step: int = 0
    # Seeds `best_avg_reward` so a resumed run cannot overwrite a good `best checkpoint` with its first eval.
    initial_best_avg_reward: float = float("-inf")
    # Audit C2: the success-based selector (`success checkpoint`) primary score and its reward tie-break.
    # Seed both on resume so a resumed run cannot overwrite a good success checkpoint with its first eval.
    initial_best_success_rate: float = float("-inf")
    initial_best_success_reward: float = float("-inf")

    # eval
    num_eval_episodes: int = 5
    num_inference_samples: int = 50_000  # for z sampling
    # Audit C2/C3: eval resets are seeded `eval_seed + ep` so repeated evals are paired instead of
    # depending on however far the global RNG has advanced since the previous eval.
    eval_seed: int = 1000
    # Audit C2/R9: primary checkpoint-selection metric across eval tasks, frozen before the run
    # (written to config.json / the log). This field RECORDS the frozen rule; it does not switch
    # selectors. The only implemented rule is "success" = mean per-task success rate (equal weight
    # per task, dense reward only as tie-break); the legacy reward selector is not available.
    selection_metric: str = "success"
    eval_every_steps: int = 10_000
    eval_tasks: list[str] = dataclasses.field(
        default_factory=lambda: ["reach", "lift_center", "lift_left", "lift_right", "lift_far_left", "lift_far_right"]
    )

    # misc
    compile: bool = False
    cudagraphs: bool = False
    device: str = DEVICE

    # WANDB
    use_wandb: bool = True
    wandb_ename: str | None = "charlessosmena0-academia-sinica"
    wandb_gname: str | None = "fb"
    wandb_pname: str | None = "so101-lift-reach-fb"
    wandb_name_prefix: str | None = None

    def __post_init__(self) -> None:
        # Audit R9: only the success-primary selector is implemented, so refuse anything else loudly
        # instead of writing a config.json that misdescribes how the checkpoint was chosen.
        if self.selection_metric != "success":
            raise ValueError(
                f"selection_metric={self.selection_metric!r}: only 'success' is "
                "implemented (success-primary, reward tie-break); the field records "
                "the frozen rule, it does not switch selectors."
            )


class Workspace:
    def __init__(self, cfg: TrainConfig, agent_cfg: FBAgentConfig) -> None:
        self.cfg = cfg
        self.agent_cfg = agent_cfg
        if self.cfg.work_dir is None:
            import string

            tmp_name = "".join(random.choice(string.ascii_uppercase + string.digits) for _ in range(10))
            self.work_dir = Path.cwd() / "tmp_fbcpr" / tmp_name
            self.cfg.work_dir = str(self.work_dir)
        else:
            self.work_dir = Path(self.cfg.work_dir)
        self.work_dir = Path(self.work_dir)
        self.work_dir.mkdir(exist_ok=True, parents=True)
        print(f"working dir: {self.work_dir}")

        if self.cfg.resume_from:
            print(f"⏩ Resuming agent from {self.cfg.resume_from} at update {self.cfg.resume_step}")
            self.agent = FBAgent.load(self.cfg.resume_from, device=self.agent_cfg.model.device)
        else:
            self.agent = FBAgent(**dataclasses.asdict(self.agent_cfg))
        set_seed_everywhere(self.cfg.seed)

        if self.cfg.use_wandb:
            exp_name = "fb"
            wandb_name = exp_name
            if self.cfg.wandb_name_prefix:
                wandb_name = f"{self.cfg.wandb_name_prefix}_{exp_name}"
            # fmt: off
            wandb_config = dataclasses.asdict(self.cfg)
            wandb.init(entity=self.cfg.wandb_ename, project=self.cfg.wandb_pname,
                group=type(self.agent).__name__ if self.cfg.wandb_gname is None else self.cfg.wandb_gname, name=wandb_name,  # mode="disabled",
                config=wandb_config)  # type: ignore
            # fmt: on

        with (self.work_dir / "config.json").open("w") as f:
            json.dump(dataclasses.asdict(self.cfg), f, indent=4)

        # my changes
        self.best_avg_reward = self.cfg.initial_best_avg_reward
        # Audit C2: success-based selection state (primary metric; reward is only the tie-break).
        self.best_success_rate = self.cfg.initial_best_success_rate
        self.best_success_reward = self.cfg.initial_best_success_reward

    def init_replay_buffer(self):
        """
        Loads the merged dataset and initializes the FB Replay Buffer.
        """
        print("⏳ Initializing Replay Buffer...")
        self.replay_buffer = {}

        # 1. Load Data using the custom load_data function we defined
        # This handles the slicing: 800,000 -> 799,999 valid transitions
        data = load_data(self.cfg.dataset_root)
        if data is None:
            raise ValueError(
                f"No parsed FB dataset found under {self.cfg.dataset_root}. Collect chunks with "
                "`python train.py` (edit CONFIG at the top) and merge them with `python merge_chunks.py`."
            )
        dataset_size = data["observation"].shape[0]

        # 2. Create the DictBuffer
        self.replay_buffer = {
            "train": DictBuffer(
                capacity=dataset_size,
                device=self.agent.device
            )
        }

        self.replay_buffer["train"].extend(data)

        del data

        print(f"✅ Buffer ready with {dataset_size} transitions.")

    def train(self):
        self.start_time = time.time()
        self.train_offline()

    def train_offline(self) -> None:
        self.init_replay_buffer()
        total_metrics = None
        n_since_log = 0
        fps_start_time = time.time()
        start = int(self.cfg.resume_step)
        last = start + int(self.cfg.num_train_steps)
        print(f"\n🚀 Starting training for {self.cfg.num_train_steps} steps (update axis {start}..{last})...")
        for t in tqdm(range(start, last)):
            if t % self.cfg.eval_every_steps == 0:
                self.eval(t)

            # torch.compiler.cudagraph_mark_step_begin()
            metrics = self.agent.update(self.replay_buffer, t)

            # we need to copy tensors returned by a cudagraph module
            if total_metrics is None:
                total_metrics = {k: metrics[k].clone() for k in metrics.keys()}
            else:
                total_metrics = {k: total_metrics[k] + metrics[k] for k in metrics.keys()}

            n_since_log += 1

            if t % self.cfg.log_every_updates == 0:
                # Upstream divides the accumulated metrics by log_every_updates and only special-cases t == 0.
                # With a resume the first print lands at t == resume_step after ONE accumulated update, so every
                # value came out ~1/1000 of the truth (visible as the plunge at the resume point in the
                # 2026-12-06 resumed logs). Count the updates actually accumulated instead.
                m_dict = {}
                for k in sorted(list(total_metrics.keys())):
                    tmp = total_metrics[k] / max(1, n_since_log)
                    m_dict[k] = np.round(tmp.mean().item(), 6)
                m_dict["duration"] = time.time() - self.start_time
                m_dict["FPS"] = max(1, n_since_log) / (time.time() - fps_start_time)
                if self.cfg.use_wandb:
                    wandb.log(
                        {f"train/{k}": v for k, v in m_dict.items()},
                        step=t,
                    )
                print(m_dict)
                total_metrics = None
                n_since_log = 0
                fps_start_time = time.time()
            if t % self.cfg.checkpoint_every_steps == 0:
                self.agent.save(str(self.work_dir / "checkpoint"))
        self.eval(last)
        self.agent.save(str(self.work_dir / "checkpoint"))
        return

    def eval(self, t):
        all_tasks_total_reward = np.zeros((len(self.cfg.eval_tasks),), dtype=np.float64)
        all_tasks_success = np.zeros((len(self.cfg.eval_tasks),), dtype=np.float64)
        print(
            f"eval selection metric: {getattr(self.cfg, 'selection_metric', 'success')} "
            f"(step {t}; per-task success v2 primary, dense reward tie-break/diagnostic)"
        )
        frames: list = []
        last_eval_task = ""
        for task_idx, task in enumerate(self.cfg.eval_tasks):
            last_eval_task = task
            task_parts = task.split("_")
            render_mode = "rgb_array" if EVAL else None
            if "reach" in task_parts[0]:
                eval_env = SO101ReachEnv(
                    render_mode=render_mode,
                    reward_type="dense",
                    control_mode="delta_end_effector",
                    fb_train=True,
                    evaluate=True,
                )
            elif "lift" in task_parts[0]:
                forced_cube_pos_idx = resolve_target_pos_idx(task_parts)

                eval_env = SO101LiftEnv(
                    render_mode=render_mode,
                    reward_type="dense",
                    control_mode="delta_end_effector",
                    fb_train=True,
                    evaluate=True,
                    forced_cube_pos_idx=forced_cube_pos_idx,
                    forced_cube_focus_idx=0  # <--- MODIFIED: Focus on Cube A
                )
            else:
                raise ValueError(f"Unknown eval task {task!r}: the name must start with 'reach' or 'lift'")

            num_ep = self.cfg.num_eval_episodes
            total_reward = np.zeros((num_ep,), dtype=np.float64)
            # Audit C2 Step 2 / C5: per-episode success diagnostics alongside the dense reward.
            # Lift success v2 = lifted >0.05 above start AND xyz distance to goal <0.05 at any step;
            # reach success = min EE->goal distance <0.05. held_high_at_end (lift curriculum gate)
            # and the legacy z-only lift predicate are kept as separate columns for the transition.
            ep_success = np.zeros((num_ep,), dtype=np.float64)
            ep_success_zonly = np.zeros((num_ep,), dtype=np.float64)
            ep_held = np.zeros((num_ep,), dtype=np.float64)
            ep_max_lift = np.zeros((num_ep,), dtype=np.float64)
            ep_min_dist = np.full((num_ep,), np.inf, dtype=np.float64)
            is_lift_task = "lift" in task_parts[0]
            eval_seed = int(getattr(self.cfg, "eval_seed", 1000))
            for ep in range(num_ep):
                # C3: z is inferred per episode AFTER this episode's reset (reach reward uses the
                # current goal; lift uses this episode's slot/goal). Seeded resets (C2/C3) make the
                # eval paired across steps instead of a lottery over global-RNG draws.
                observation, _ = eval_env.reset(seed=eval_seed + ep)
                z = self.reward_inference(task_parts, eval_env).reshape(1, -1)
                ep_frames = []
                done = False
                lifted_at_goal = False
                lifted_at_goal_zonly = False
                while not done:
                    with torch.no_grad(), eval_mode(self.agent._model):
                        obs = torch.tensor(observation, device=self.agent.device, dtype=torch.float32).reshape(1, -1)
                        action = self.agent.act(obs=obs, z=z, mean=True).cpu().numpy()[0]
                    observation_, reward, terminated, truncated, info = eval_env.step(action)
                    done = terminated or truncated
                    observation = observation_
                    total_reward[ep] += reward

                    if is_lift_task:
                        cube = eval_env.data.xpos[eval_env.target_cube_id]
                        dz = float(cube[2] - eval_env.object_start_height)
                        ep_max_lift[ep] = max(ep_max_lift[ep], dz)
                        xyz_dist = float(np.linalg.norm(cube - eval_env.dynamic_goal_pos))
                        ep_min_dist[ep] = min(ep_min_dist[ep], xyz_dist)
                        lifted_at_goal |= bool(dz > 0.05 and xyz_dist < 0.05)
                        lifted_at_goal_zonly |= bool(
                            dz > 0.05 and abs(float(cube[2] - eval_env.dynamic_goal_pos[2])) < 0.05
                        )
                    else:
                        ee = eval_env.data.site_xpos[eval_env.gripper_site_id]
                        ep_min_dist[ep] = min(
                            ep_min_dist[ep], float(np.linalg.norm(ee - eval_env.dynamic_goal_pos))
                        )

                    if EVAL:
                        frame = eval_env.render()
                        ep_frames.append(frame)

                    if ep == 0:
                        frames = ep_frames

                if is_lift_task:
                    ep_success[ep] = 1.0 if lifted_at_goal else 0.0
                    ep_success_zonly[ep] = 1.0 if lifted_at_goal_zonly else 0.0
                    final_z = float(eval_env.data.xpos[eval_env.target_cube_id][2])
                    ep_held[ep] = 1.0 if bool(
                        eval_env.z_height_achieved and final_z > eval_env.base_pos_world[2] + 0.05
                    ) else 0.0
                else:
                    ep_success[ep] = 1.0 if ep_min_dist[ep] < 0.05 else 0.0

                eval_env.close()

            m_dict = {
                "reward": np.mean(total_reward),
                "reward#std": np.std(total_reward),
                "success_rate": np.mean(ep_success),
                "success_rate_zonly": np.mean(ep_success_zonly) if is_lift_task else np.mean(ep_success),
                "held_high_at_end_rate": np.mean(ep_held) if is_lift_task else -1.0,
                "max_lift_mean": np.mean(ep_max_lift) if is_lift_task else 0.0,
                "min_goal_dist_mean": np.mean(ep_min_dist),
            }
            all_tasks_total_reward[task_idx] = m_dict["reward"]
            all_tasks_success[task_idx] = m_dict["success_rate"]
            if self.cfg.use_wandb:
                wandb.log(
                    {f"{task}/{k}": v for k, v in m_dict.items()},
                    step=t,
                )

            print(f"{task}: {m_dict}")
        all_tasks_avg_reward = np.mean(all_tasks_total_reward)
        # Audit C2 Step 2: primary selection is mean per-task success (equal weight per task);
        # raw dense-reward mean mixes incompatible per-task scales and is farmable on lift, so it
        # is kept only as tie-break/diagnostic and for the legacy `best checkpoint` during the
        # transition. The success winner goes to a NEW directory so the two never overwrite.
        all_tasks_avg_success = float(np.mean(all_tasks_success)) if len(all_tasks_success) else 0.0
        if is_better_success(
            all_tasks_avg_success, float(all_tasks_avg_reward),
            self.best_success_rate, self.best_success_reward,
        ):
            prev_success = self.best_success_rate
            self.best_success_rate = all_tasks_avg_success
            self.best_success_reward = float(all_tasks_avg_reward)
            self.agent.save(str(self.work_dir / "success checkpoint"))
            print(
                f"🌟 New Success-Best Model! Avg Success: {all_tasks_avg_success:.3f} "
                f"(Was: {prev_success:.3f}) Avg Reward: {all_tasks_avg_reward:.2f} "
                f"-> success checkpoint"
            )
        if all_tasks_avg_reward > self.best_avg_reward:
            self.best_avg_reward = all_tasks_avg_reward
            self.agent.save(str(self.work_dir / "best checkpoint"))
            print(f"🌟 New Best Model! Avg Reward: {all_tasks_avg_reward:.2f} (Was: {self.best_avg_reward:.2f})")

        if EVAL and frames:
            video_name = f"{last_eval_task}_eval{t}.mp4"
            imageio.mimsave(str(self.work_dir / video_name), frames, fps=30)
            print(f"   💾 Saved video to {video_name}")

    def _sample_for_inference(self, task_parts) -> dict:
        """Seeded (and, for a named lift slot, slot-stratified) batch for `reward_inference`.

        Audit C2/C4: `DictBuffer.sample()` draws from the global torch RNG, so the same weights used
        to produce cell rewards differing by up to +-250 between evals. Here the draw uses a local
        generator seeded from `cfg.seed` (default 0 for the SimpleNamespace cfgs used by the latent
        search), so repeated calls are reproducible and the training RNG is untouched. For a named
        lift slot only ~1/5 of pooled rows have a non-zero reward (the slot mask), so sampling is
        stratified to that slot's rows when the buffer storage carries `next/cube_pos_idxs`;
        anything else (reach, generic lift, buffers without the key) falls back to the seeded
        uniform draw.
        """
        buffer = self.replay_buffer["train"]
        num_samples = int(self.cfg.num_inference_samples)
        seed = int(getattr(self.cfg, "seed", 0))
        storage = getattr(buffer, "storage", None)

        def extract(idx: torch.Tensor) -> dict:
            def rec(node: dict) -> dict:
                return {
                    k: (rec(v) if isinstance(v, dict) else v[idx])
                    for k, v in node.items()
                }
            return cast(dict, rec(storage))

        target_idx = -1
        if task_parts and "lift" in task_parts[0]:
            try:
                target_idx = resolve_target_pos_idx(task_parts)
            except ValueError:
                target_idx = -1
        if target_idx != -1 and storage is not None:
            try:
                slot_col = storage["next"]["cube_pos_idxs"]
            except (KeyError, TypeError):
                slot_col = None
            if slot_col is not None:
                match = torch.nonzero(slot_col.reshape(-1) == target_idx).flatten()
                if match.numel() > 0:
                    gen = torch.Generator(device=match.device)
                    gen.manual_seed(seed)
                    pick = torch.randint(0, match.numel(), (num_samples,), generator=gen, device=match.device)
                    return extract(match[pick])
        gen = torch.Generator(device=buffer.device)
        gen.manual_seed(seed)
        idx = torch.randint(0, len(buffer), (num_samples,), generator=gen, device=buffer.device)
        return cast(dict, extract(idx)) if storage is not None else buffer.sample(num_samples)

    def reward_inference(self, task_parts, env) -> torch.Tensor:
        # 1. Sample a batch (seeded / slot-stratified, audit C2/C4). Unbound-style call on purpose:
        # src/latent_search's RewardSearch borrows this method without subclassing Workspace, so
        # `self._sample_for_inference` would not resolve on it.
        batch = Workspace._sample_for_inference(self, task_parts)

        # Unpack commonly used batch items
        # 1. Next Observation (Target for FB)
        # FB buffers nest the "next" transitions; metamotivo annotates DictBuffer.sample() as
        # Dict[str, Tensor], so cast once for the nested lookups below.
        next_batch = cast(dict, batch["next"])
        obs = next_batch["observation"]

        # 2. Metadata stored at TOP LEVEL (index t) in load_data
        task_ids = batch["task_ids"]
        episode_ids = batch["episode_ids"]

        # 3. Metadata stored in 'NEXT' (index t+1 or constant) in load_data
        # We explicitly moved these to 'next' in the previous step
        cube_focus_idxs = next_batch["cube_focus_idxs"]
        cube_pos_idxs = next_batch["cube_pos_idxs"]

        calculated_reward = None

        # 2. Route to correct logic
        if "reach" in task_parts[0]:
            # Reach requires the env to know the current goal
            calculated_reward = env._compute_fb_reward(obs=obs)

        elif "lift" in task_parts[0]:
            # Same resolver as Workspace.eval above, so the env being simulated and the reward it is
            # scored with cannot disagree about which slot a task name means.
            target_idx = resolve_target_pos_idx(task_parts)

            calculated_reward = env._compute_fb_reward(
                obs=obs,
                task_ids=task_ids,
                episode_ids=episode_ids,
                cube_focus_idxs=cube_focus_idxs,
                cube_pos_idxs=cube_pos_idxs,
                target_pos_idx=target_idx
            )

        # 3. Perform Inference
        if calculated_reward is None:
            # Fallback (Should not happen)
            calculated_reward = torch.zeros((obs.shape[0], 1), device=obs.device)

        z = self.agent._model.reward_inference(
            next_obs=obs,
            reward=calculated_reward,
        )
        return z


if __name__ == "__main__":
    config = tyro.cli(TrainConfig)

    # fb_train=True to get fb observation space
    env = SO101ReachEnv(fb_train=True, evaluate=True, control_mode="delta_end_effector")
    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape
    if obs_shape is None or act_shape is None:
        raise ValueError("SO101ReachEnv spaces must be Box spaces with a defined shape")
    observation_dim = obs_shape[0]
    action_dim = act_shape[0]
    del env
    agent_config = create_agent(
        observation_dim=observation_dim,
        action_dim=action_dim,
        device=config.device,
        compile=config.compile,
        cudagraphs=config.cudagraphs,
    )

    if DEBUG or EVAL:
        config.log_every_updates = 100
        config.eval_every_steps = 100
        config.num_eval_episodes = 1
        config.use_wandb = False

    ws = Workspace(config, agent_cfg=agent_config)
    if not EVAL:
        ws.train()

    if EVAL:
        # print("Starting  Evaluation...")
        # ws.init_replay_buffer()
        # ws.agent = FBAgent.load(str(ws.work_dir / "server/checkpoint"), device=ws.cfg.device)
        # # ws.agent.load(str(ws.work_dir / "checkpoint"), device=ws.cfg.device)
        # ws.eval(0)

        print("Starting Best Evaluation...")
        ws.init_replay_buffer()
        # Workspace.eval saves to work_dir/"best checkpoint"; there is no "server/" directory, so the
        # previous path could never load what this script wrote.
        ws.agent = FBAgent.load(str(ws.work_dir / "best checkpoint"), device=ws.cfg.device)
        # ws.agent.load(str(ws.work_dir / "checkpoint"), device=ws.cfg.device)
        # while True:
        #     ws.eval(0)
        #     if ws.best_avg_reward > 400.0:
        #         break
        ws.eval(0)
        ws.eval(1)
        ws.eval(2)
