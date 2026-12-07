# Audit smoke 2: FB-CPR discriminator -- does it separate expert vs train OBS, or expert-z vs ZERO-z?
# Run from src/ on the repo GPU:
#   cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl ../.venv/bin/python ../temp/audit_2026-12-07/final/scripts/smoke_cpr_discriminator.py
# Hypothesis (temp/fb_cpr_train.py:366 + metamotivo fb_cpr/agent.py:163-181): the train buffer's "z" is a
# ZEROS placeholder and update_discriminator is called BEFORE relabel_ratio replaces train_z, so negatives are
# (train_obs, 0-vector) while positives are (expert_obs, expert_z with ||z||=10). A discriminator that keys on
# ||z|| saturates without ever seeing a realistic negative pair.
import sys

sys.path.insert(0, "/home/charles/Robotic-Arm-FB-CPR/src")

import numpy as np
import torch
from metamotivo.fb_cpr import FBcprAgent  # noqa: E402

CKPT = "/mnt/idlab-nas/users/charles/robo-arm-fbcpr/checkpoints/fbcpr_run1/best checkpoint"
EXPERT = "/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/expert/expert_lift_center.npz"
dev = "cuda" if torch.cuda.is_available() else "cpu"
agent = FBcprAgent.load(CKPT, device=dev)
model = agent._model
print(f"loaded {CKPT} on {dev}; seq_length={model.cfg.seq_length} z_dim={model.cfg.archi.z_dim} "
      f"norm_obs={model.cfg.norm_obs} expert_asm_ratio={agent.cfg.train.expert_asm_ratio} "
      f"relabel_ratio={agent.cfg.train.relabel_ratio}")

d = np.load(EXPERT)
obs_all = d["observations"][:2048].astype(np.float32)          # expert-lift obs (also in train buffer distribution)
lengths = d["ep_lengths"]
print(f"expert obs {obs_all.shape}, first ep lengths {lengths[:3]}")

obs = torch.tensor(obs_all, device=dev)
# expert z for each obs: encode_expert over windows of seq_length flattened rows (metamotivo folds batch//L x L)
L = int(model.cfg.seq_length)
n_win = (len(obs_all) // L) * L
with torch.no_grad():
    blocks = obs[:n_win].view(-1, L, 65)                       # windows
    z_expert_win = model.project_z(model._backward_map(blocks.reshape(-1, 65)).view(-1, L, model.cfg.archi.z_dim).mean(1))
    z_expert = z_expert_win.repeat_interleave(L, dim=0)[:len(obs_all)]
    z_goal = model.project_z(model._backward_map(obs))
    g = torch.Generator(device="cpu").manual_seed(0)
    z_rand = model.project_z(torch.randn(len(obs_all), model.cfg.archi.z_dim, generator=g).to(dev))
    z_zero = torch.zeros_like(z_rand)
    perm = torch.randperm(len(obs_all), device=dev)
    z_shuffled = z_expert[perm]

disc = model._discriminator
def logits(o, z):
    with torch.no_grad():
        return disc.compute_logits(o, z).reshape(-1).float().cpu().numpy()

def show(name, o, z):
    v = logits(o, z)
    print(f"  {name:44s} logit mean={v.mean():+8.3f} sd={v.std():6.3f}  |z| mean={float(z.norm(dim=1).mean()):5.2f}")
    return v

print("\n=== same expert obs, vary only z ===")
show("(expert_obs, expert_z matched)", obs, z_expert)
show("(expert_obs, expert_z SHUFFLED)", obs, z_shuffled)
show("(expert_obs, goal_z = B(next_obs))", obs, z_goal)
show("(expert_obs, random sphere z)", obs, z_rand)
show("(expert_obs, ZERO z)  <-- discriminator's train negative", obs, z_zero)
print("\n=== same z, vary obs source ===")
obs_shuf = obs[torch.randperm(len(obs_all), device=dev)]
show("(shuffled expert_obs, expert_z matched)", obs_shuf, z_expert)
show("(shuffled expert_obs, ZERO z)", obs_shuf, z_zero)
a = logits(obs, z_expert); b = logits(obs, z_zero); c = logits(obs_shuf, z_expert)
print(f"\n  effect of changing z (expert->zero, same obs): {abs(a.mean()-b.mean()):.3f} logit units")
print(f"  effect of changing obs (matched->shuffled, same z): {abs(a.mean()-c.mean()):.3f} logit units")
print("  If the first >> second, the trained discriminator separates by z-norm, not by expert-ness of obs.")
