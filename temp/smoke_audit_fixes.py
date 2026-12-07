# Smoke tests for the audit_fb.md C1-C6 fixes (temp/audit_fb.md). NOT a training run:
# tiny synthetic buffers + a tiny CPU FB-CPR agent, no NAS datasets, no eval episodes.
#
#   cd src && MUJOCO_GL=egl ../.venv/bin/python ../temp/smoke_audit_fixes.py
#
# Sections: A=C4 lift FB reward (band+xy) & C5 sparse/hold v2, B=C2 selection rule,
# C=C2/C4 seeded+stratified reward_inference & C3 reach goal dependence,
# D=C1 discriminator order (spy) + relabel guard on a tiny CorrectedFBcprAgent,
# E=audit R1-R11 regressions (distinct lockstep envs, horizon denominators, align postfix,
# resume seeding, scoped cleanup, optimizer guards, None handling, `which` modes).
from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO, "src")
os.chdir(SRC_DIR)  # environment.py opens ../simulation/scene.xml relative to CWD
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from environment import SO101LiftEnv, SO101ReachEnv  # noqa: E402
from latent_search.so101_latent_search import hold_signal  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}")
    if not cond:
        FAILURES.append(name)


print("=== A. C4 lift _compute_fb_reward: goal band [0.19,0.24] + xy term; C5 sparse/hold v2 ===")
env = SO101LiftEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                   fb_train=True, evaluate=True, forced_cube_pos_idx=0, forced_cube_focus_idx=0)
env.reset(seed=0)
# slot xy in fb_obs coords = cube_start_positions[:2] - model base pos (-0.45, 0): slot0 (0.20, 0)
obs = torch.zeros((8, 65), dtype=torch.float32)


def row(i, ax, ay, az, bx=0.20, by=0.0, bz=0.01):
    obs[i, 29], obs[i, 30], obs[i, 31] = ax, ay, az
    obs[i, 47], obs[i, 48], obs[i, 49] = bx, by, bz


row(0, 0.20, 0.0, 0.22)          # at slot xy, mid-band -> 1
row(1, 0.20, 0.0, 0.22, bz=0.01)  # focus=1 below: active cube B on table -> exp(-10*0.18)
row(2, 0.45, 0.0, 0.22)          # +0.25 m in x from slot -> exp(-0.25/0.075)
row(3, 0.20, 0.0, 0.19)          # band low edge -> 1
row(4, 0.20, 0.0, 0.24)          # band high edge -> 1
row(5, 0.20, 0.0, 0.01)          # on table -> exp(-10*0.18)
row(6, 0.20, 0.0, 0.22)          # wrong slot for target 0 (pos=1 below) -> 0 by mask
row(7, 0.20, -0.15, 0.22)        # slot2 xy, pos=2, target=-1 below -> 1 (per-row slot xy)
focus = torch.tensor([[0], [1], [0], [0], [0], [0], [0], [0]])
pos = torch.tensor([[0], [0], [0], [0], [0], [0], [1], [2]])
got = env._compute_fb_reward(obs, None, None, focus, pos, 0).reshape(-1)
got_any = env._compute_fb_reward(obs, None, None, focus, pos, -1).reshape(-1)
exp_low = float(np.exp(-10 * 0.18))
exp_xy = float(np.exp(-0.25 / 0.075))
print(f"  rewards(target0)={[round(float(x), 4) for x in got]}")
print(f"  expected        =[1.0, {exp_low:.4f}, {exp_xy:.4f}, 1.0, 1.0, {exp_low:.4f}, 0.0, ~0 (masked)]")
check("C4 row0 slot+band =1", abs(float(got[0]) - 1.0) < 1e-3)
check("C4 row1 focus-B on table low", abs(float(got[1]) - exp_low) < 1e-3)
check("C4 row2 xy-offset penalised", abs(float(got[2]) - exp_xy) < 1e-3)
check("C4 row3/4 band edges =1", abs(float(got[3]) - 1) < 1e-3 and abs(float(got[4]) - 1) < 1e-3)
check("C4 row5 on-table low", abs(float(got[5]) - exp_low) < 1e-3)
check("C4 row6 wrong slot =0", float(got[6]) == 0.0)
check("C4 row7 target=-1 per-row slot =1", abs(float(got_any[7]) - 1.0) < 1e-3,
      f"got {float(got_any[7]):.4f}")

adr = int(env.model.jnt_qposadr[env.cube_a_jnt_id])


def set_cube_a(p):
    env.data.qpos[adr:adr + 3] = p
    env.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(env.model, env.data)


goal = env.dynamic_goal_pos.copy()
set_cube_a(goal)
check("C5 cube at goal xyz: hold strict=1 soft~1",
      hold_signal(env, strict=True) == 1.0 and abs(hold_signal(env) - 1.0) < 1e-6,
      f"soft={hold_signal(env):.3f}")
env.reward_type = "sparse"
check("C5 sparse at goal xyz =1.0 (0.5 lifted + 0.5 goal)", float(env._compute_reward(np.zeros(7))) == 1.0)
side = goal.copy(); side[0] += 0.25
set_cube_a(side)
check("C5 cube at goal HEIGHT +0.25m x: hold strict=0 soft~0.167",
      hold_signal(env, strict=True) == 0.0 and abs(hold_signal(env) - 0.5 / 3) < 0.01,
      f"soft={hold_signal(env):.3f} strict={hold_signal(env, strict=True)}")
check("C5 sparse offset =0.5 (lifted only, xyz is_goal false)", float(env._compute_reward(np.zeros(7))) == 0.5)
env.close()

print("\n=== B. C2 selection rule: success primary, reward tie-break ===")
import fb_train as F  # noqa: E402

check("C2 zero-success high-reward does NOT beat succeeding",
      not F.is_better_success(0.0, 800.0, 0.10, 200.0))
check("C2 succeeding lower-reward DOES beat zero-success",
      F.is_better_success(0.10, 200.0, 0.0, 800.0))
check("C2 tie on success -> reward decides",
      F.is_better_success(0.10, 300.0, 0.10, 200.0) and not F.is_better_success(0.10, 100.0, 0.10, 200.0))

print("\n=== C. C2/C4 seeded+stratified reward_inference; C3 reach goal dependence ===")
rng = np.random.default_rng(0)
n = 400
slots = np.tile(np.arange(5), n // 5)
next_obs = rng.normal(size=(n, 65)).astype(np.float32) * 0.1
next_obs[:, 0] = slots  # marker column the fake model inspects
data = {
    "observation": rng.normal(size=(n, 65)).astype(np.float32) * 0.1,
    "action": rng.normal(size=(n, 7)).astype(np.float32),
    "task_ids": np.zeros((n, 1), dtype=np.int32),
    "episode_ids": np.zeros((n, 1), dtype=np.int32),
    "next": {
        "observation": next_obs,
        "reward": np.zeros((n, 1), dtype=np.float32),
        "terminated": np.zeros((n, 1), dtype=bool),
        "cube_focus_idxs": np.zeros((n, 1), dtype=np.int32),
        "cube_pos_idxs": slots.reshape(-1, 1).astype(np.int32),
    },
}
from metamotivo.buffers.buffers import DictBuffer  # noqa: E402

buf = DictBuffer(capacity=n, device="cpu")
buf.extend(data)


class FakeModel:
    def __init__(self):
        self.seen_obs = None

    def reward_inference(self, next_obs, reward):
        self.seen_obs = next_obs.detach().clone()
        return (reward * next_obs[:, :10]).mean(dim=0, keepdim=True)


ws = object.__new__(F.Workspace)
from types import SimpleNamespace  # noqa: E402

ws.cfg = SimpleNamespace(num_inference_samples=40, seed=123)
ws.replay_buffer = {"train": buf}
fake = FakeModel()
ws.agent = SimpleNamespace(_model=fake)

lift_env = SO101LiftEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                        fb_train=True, evaluate=True, forced_cube_pos_idx=0, forced_cube_focus_idx=0)
lift_env.reset(seed=0)
z1 = ws.reward_inference(["lift", "center"], lift_env)
seen1 = fake.seen_obs.clone()
sampled_slots = set(int(x) for x in seen1[:, 0].tolist())
check("C4 stratified: lift_center inference sampled only slot-0 rows", sampled_slots == {0},
      f"slots={sampled_slots}")
_ = torch.randn(1000)  # perturb global RNG; seeded inference must be unaffected
z2 = ws.reward_inference(["lift", "center"], lift_env)
check("C2 seeded: repeat inference identical despite global RNG use",
      torch.equal(z1, z2) and torch.equal(seen1, fake.seen_obs))
lift_env.close()

renv = SO101ReachEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                     fb_train=True, evaluate=True)
renv.reset(seed=1000); g1 = renv.dynamic_goal_pos.copy()
za = ws.reward_inference(["reach"], renv)
renv.reset(seed=1001); g2 = renv.dynamic_goal_pos.copy()
zb = ws.reward_inference(["reach"], renv)
check("C3 reach goals differ across seeded resets", float(np.linalg.norm(g1 - g2)) > 1e-6,
      f"|g1-g2|={np.linalg.norm(g1 - g2):.3f}")
check("C3 reach z follows the episode goal (same batch, different z)", not torch.allclose(za, zb))
renv.close()

# RewardSearch (latent_search) borrows Workspace.reward_inference WITHOUT subclassing Workspace:
# the seeded sampler must still resolve on it.
from latent_search.so101_latent_search import RewardSearch  # noqa: E402

fake2 = FakeModel()
rs = RewardSearch(SimpleNamespace(_model=fake2), {"train": buf}, 40, seed=123)
renv2 = SO101ReachEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                      fb_train=True, evaluate=True)
renv2.reset(seed=1000)
z_rs = rs.reward_inference(["reach"], renv2)
check("C3 RewardSearch duck-typed reward_inference runs (seeded sampler resolves)", z_rs.shape[0] >= 1)
renv2.close()

print("\n=== D. C1 CorrectedFBcprAgent: mixed z BEFORE discriminator; negatives non-zero; guard ===")
import dataclasses  # noqa: E402

import fb_cpr_train as C  # noqa: E402
from metamotivo.fb_cpr.model import config_from_dict  # noqa: E402
from metamotivo.fb_cpr import FBcprAgentConfig  # noqa: E402
from metamotivo.buffers.buffers import TrajectoryBuffer  # noqa: E402

fb_cfg = F.create_agent(observation_dim=65, action_dim=7, device="cpu", compile=False, cudagraphs=False)
cpr_cfg = config_from_dict(dataclasses.asdict(fb_cfg), FBcprAgentConfig)
cpr_cfg.model.seq_length = 2
cpr_cfg.train.batch_size = 16
cpr_cfg.train.expert_asm_ratio = 0.2
cpr_cfg.train.train_goal_ratio = 0.6
agent = C.CorrectedFBcprAgent(**dataclasses.asdict(cpr_cfg))
check("C1 guard accepts relabel_ratio=1 (default)", agent.cfg.train.relabel_ratio == 1)

bad_cfg = dataclasses.replace(cpr_cfg.train, relabel_ratio=0.5)
bad_kwargs = dataclasses.asdict(cpr_cfg)
bad_kwargs["train"] = dataclasses.asdict(bad_cfg)
try:
    C.CorrectedFBcprAgent(**bad_kwargs)
    check("C1 guard rejects relabel_ratio=0.5", False, "no exception")
except ValueError as exc:
    check("C1 guard rejects relabel_ratio=0.5", True, str(exc)[:60])

m = 256
trng = np.random.default_rng(1)
train_data = {
    "observation": (trng.normal(size=(m, 65)) * 0.1).astype(np.float32),
    "action": trng.normal(size=(m, 7)).astype(np.float32),
    "physics": trng.normal(size=(m, 38)).astype(np.float32),
    "task_ids": np.zeros((m, 1), dtype=np.int32),
    "episode_ids": np.zeros((m, 1), dtype=np.int32),
    "z": np.zeros((m, 100), dtype=np.float32),  # the placeholder that used to be the negatives
    "next": {
        "observation": (trng.normal(size=(m, 65)) * 0.1).astype(np.float32),
        "physics": trng.normal(size=(m, 38)).astype(np.float32),
        "reward": np.zeros((m, 1), dtype=np.float32),
        "terminated": np.zeros((m, 1), dtype=bool),
    },
}
tbuf = DictBuffer(capacity=m, device="cpu")
tbuf.extend(train_data)
ebuf = TrajectoryBuffer(capacity=8, device="cpu", seq_length=2,
                        output_key_t=["observation"], output_key_tp1=["observation"])
ebuf.extend([{"observation": (trng.normal(size=(20, 65)) * 0.1).astype(np.float32)} for _ in range(8)])
buffers = {"train": tbuf, "expert_slicer": ebuf}

events: list[str] = []
neg_norms: list[float] = []
orig_sample = agent.sample_mixed_z
orig_disc = agent.update_discriminator


def sample_spy(*a, **k):
    events.append("sample_mixed_z")
    return orig_sample(*a, **k)


def disc_spy(*a, **k):
    events.append("update_discriminator")
    tz = k.get("train_z", a[3] if len(a) > 3 else None)
    neg_norms.append(float(tz.norm(dim=1).mean()))
    return orig_disc(*a, **k)


agent.sample_mixed_z = sample_spy  # type: ignore[method-assign]
agent.update_discriminator = disc_spy  # type: ignore[method-assign]
last_metrics = None
for step in range(3):
    last_metrics = agent.update(buffers, step)
print(f"  events={events}")
print(f"  discriminator negative |train_z| means={[round(x, 3) for x in neg_norms]} (zero-z bug would be 0.0)")
if last_metrics is not None:
    print(f"  disc_expert_loss={float(last_metrics['disc_expert_loss']):.4f} "
          f"disc_train_loss={float(last_metrics['disc_train_loss']):.4f} "
          f"mean_disc_reward={float(last_metrics['mean_disc_reward']):.4f} (saturated bug: ~0.00622/~0.00622/+4.40)")
check("C1 order: sample_mixed_z before update_discriminator (every update)",
      events[:2] == ["sample_mixed_z", "update_discriminator"]
      and events[2:4] == ["sample_mixed_z", "update_discriminator"]
      and events[4:6] == ["sample_mixed_z", "update_discriminator"])
check("C1 negatives are mixed-z (|z|~10), not the zero placeholder",
      len(neg_norms) == 3 and all(x > 9.0 for x in neg_norms))

print("\n=== E. Audit R1-R11 regressions ===")
import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import tempfile  # noqa: E402

import latent_search.so101_latent_search as LS  # noqa: E402
import latent_search.so101_seq_search as SEQ  # noqa: E402

RESET_LOG: list[int] = []


class FakeEnv:
    def __init__(self, reward: float = 0.0, max_episode_steps: int = 100):
        self.reward = reward
        self.max_episode_steps = max_episode_steps

    def reset(self, seed=None):
        RESET_LOG.append(id(self))
        return np.zeros(65, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(65, dtype=np.float32), self.reward, False, False, {}


class FakeModel:
    cfg = SimpleNamespace(archi=SimpleNamespace(z_dim=100))

    def act(self, obs, z, mean=True):
        return torch.zeros((obs.shape[0], 7))


def reset_chunks(n_per_batch: int, n_batches: int) -> list[list[int]]:
    return [RESET_LOG[i * n_per_batch:(i + 1) * n_per_batch] for i in range(n_batches)]


# ---- R1 + R6(single): return_cost/hold_cost use distinct envs and the effective horizon
prob = object.__new__(LS.AlignProblem)
prob.model, prob.device = FakeModel(), "cpu"
prob.cost_seeds, prob.rollout_steps, prob.effective_steps, prob.reward_scale = (11, 12, 13, 14), 200, 3, 2.5
prob.envs = [FakeEnv() for _ in range(32)]  # slots=16 x refs=2 pool, the old aliasing defaults
RESET_LOG.clear()
_ = prob.return_cost(np.zeros((16, 100)))
chunks = reset_chunks(16, 4)
check("R1 return_cost: 16 distinct envs per seed batch (defaults slots16/refs2/seeds4)",
      all(len(set(c)) == 16 for c in chunks) and all(set(c) == set(chunks[0]) for c in chunks),
      f"distinct={[len(set(c)) for c in chunks]}")
_orig_hold = LS.hold_signal
LS.hold_signal = lambda env, strict=False: 1.0 if strict else 0.5  # noqa: E731
RESET_LOG.clear()
_hcost, _hsoft, _hstrict = prob.hold_cost(np.zeros((16, 100)))
LS.hold_signal = _orig_hold
chunks = reset_chunks(16, 4)
check("R1 hold_cost: 16 distinct envs per seed batch",
      all(len(set(c)) == 16 for c in chunks) and abs(float(_hcost[0]) - 0.25) < 1e-9,
      f"distinct={[len(set(c)) for c in chunks]} cost0={float(_hcost[0]):.3f}")

_orig_embed, _orig_select = LS.embed, LS.select_start_mode
LS.embed = lambda model, obs, device: np.ones((len(obs), 10))  # noqa: E731
LS.select_start_mode = lambda env, ep, seed=0, reset_seeds=6: ("physics", seed, 0.0)  # noqa: E731
prob6 = LS.AlignProblem(SimpleNamespace(_model=FakeModel()),
                        [SimpleNamespace(ref_obs=np.zeros((151, 65)), obs=np.zeros((151, 65)))],
                        [FakeEnv(reward=2.5, max_episode_steps=100)], "cpu",
                        objective="reward", cost_seeds=(11,), rollout_steps=200, reward_scale=2.5)
check("R6 single: effective_steps = min(200, reach horizon 100)", prob6.effective_steps == 100)
check("R6 single: perfect-reward candidate reaches task_cost 0 (not floored at 0.5)",
      abs(float(prob6.return_cost(np.zeros((1, 100)))[0])) < 1e-9)
LS.hold_signal = lambda env, strict=False: 1.0  # noqa: E731
check("R6 single: perfect hold candidate reaches hold_cost 0",
      abs(float(prob6.hold_cost(np.zeros((1, 100)))[0][0])) < 1e-9)
LS.hold_signal = _orig_hold
LS.embed, LS.select_start_mode = _orig_embed, _orig_select

# ---- R5: align_cost scores post-step frames only, early termination stays 0
prob5 = object.__new__(LS.AlignProblem)
prob5.model, prob5.device = FakeModel(), "cpu"
prob5.refs = [SimpleNamespace(steps=60)]
prob5.envs = [FakeEnv()]
prob5.Bg = [np.ones((60, 10))]
LS.embed = lambda model, obs, device: np.ones((len(obs), 10))  # noqa: E731
prob5.rollout_obs = lambda env, ep, z, j: np.zeros((4, 65))  # frame0 + 3 post-step frames, then terminated
early = float(prob5.align_cost(np.zeros((1, 100)))[0])
check("R5 align: termination at step 3/60 scores 1 - 3/59, not a prefix mean",
      abs(early - (1.0 - 3.0 / 59.0)) < 1e-9, f"cost={early:.5f} expected={1 - 3 / 59:.5f}")
prob5.rollout_obs = lambda env, ep, z, j: np.zeros((60, 65))  # noqa: E731
perfect = float(prob5.align_cost(np.zeros((1, 100)))[0])
check("R5 align: perfect replay costs 0.0", abs(perfect) < 1e-12, f"cost={perfect}")
LS.embed = _orig_embed

# ---- R6(seq) + R1(seq): S capped at the episode horizon; rollouts_batch asserts distinct envs
_orig_sembed, _orig_sselect, _orig_shold = SEQ.embed, SEQ.select_start_mode, SEQ.hold_signal
SEQ.embed = lambda model, obs, device: np.ones((len(obs), 4))  # noqa: E731
SEQ.select_start_mode = lambda env, ep, seed=0, reset_seeds=12: ("physics", seed, 0.0)  # noqa: E731
seqprob = SEQ.SeqAlignProblem(SimpleNamespace(_model=FakeModel()),
                              [SimpleNamespace(ref_obs=np.zeros((151, 65)), obs=np.zeros((151, 65)))],
                              [FakeEnv(max_episode_steps=100)], "cpu",
                              objective="reward", cost_seeds=(11,), align_steps=60, reward_scale=2.5)
check("R6 seq: S capped at reach horizon 100 (was 150)", seqprob.S == 100, f"S={seqprob.S}")
SEQ.embed, SEQ.select_start_mode = _orig_sembed, _orig_sselect

sprob = object.__new__(SEQ.SeqAlignProblem)
sprob.model, sprob.device, sprob.S, sprob.z_scale = FakeModel(), "cpu", 2, 1.0
sprob.refs = [SimpleNamespace(obs=np.zeros((3, 65)))]
sprob.starts = [("physics", 0, 0.0)]
sprob.cost_seeds = (11, 12, 13, 14)
sprob.reward_scale = 2.5
sprob.envs = [FakeEnv() for _ in range(64)]
SEQ.hold_signal = lambda env, strict=False: 0.0  # noqa: E731
_aliased = FakeEnv()
try:
    sprob.rollouts_batch(sprob.refs[0], np.zeros((2, 2, 100)), [_aliased, _aliased], 0, start_seed=11)
    check("R1 seq rollouts_batch: aliased envs raise AssertionError", False, "no exception")
except AssertionError:
    check("R1 seq rollouts_batch: aliased envs raise AssertionError", True)
_out, _rew, _h, _s = sprob.rollouts_batch(sprob.refs[0], np.zeros((2, 2, 100)),
                                          [FakeEnv(), FakeEnv()], 0, start_seed=11)
check("R1 seq rollouts_batch: distinct envs roll out", _out.shape == (2, 3, 65) and _rew.shape == (2, 2))
RESET_LOG.clear()
_ = sprob.return_r(np.zeros((16, 2, 100)))
chunks = reset_chunks(16, 4)
check("R1 seq return_r: 16 distinct envs per seed batch, same first-16 reused",
      all(len(set(c)) == 16 for c in chunks) and all(set(c) == set(chunks[0]) for c in chunks),
      f"distinct={[len(set(c)) for c in chunks]}")
SEQ.hold_signal = _orig_shold

# ---- R8: TAGeneric ask shape at z_dim=100; antithetic / cmaes fail fast at parse time
_mu = np.random.default_rng(0).standard_normal((5, 100))
_ta_out = SEQ.TAGeneric(_mu, sigma=0.01, n=4, iters=2, seed=0).ask()
check("R8 TA: ask shape (n+1, S, 100) at z_dim=100", _ta_out.shape == (5, 5, 100), f"{_ta_out.shape}")


def expect_parse_exit(argv, main_fn):
    backup = sys.argv
    sys.argv = argv
    err = io.StringIO()
    code = None
    try:
        with contextlib.redirect_stderr(err):
            main_fn()
    except SystemExit as exc:
        code = exc.code
    finally:
        sys.argv = backup
    return code, err.getvalue()


_code, _err = expect_parse_exit(
    ["so101_seq_search.py", "--ckpt", "/nonexistent", "--n", "3", "--antithetic"], SEQ.main)
check("R8 seq: odd --n --antithetic exits 2 at parse time",
      _code == 2 and "--antithetic needs an even --n" in _err, _err.strip()[:80])
if importlib.util.find_spec("cma") is None:
    _code, _err = expect_parse_exit(
        ["so101_latent_search.py", "--ckpt", "/nonexistent", "--algo", "cmaes"], LS.main)
    check("R8 single: --algo cmaes without pycma exits 2 before loading",
          _code == 2 and "pycma" in _err, _err.strip()[:80])
else:
    check("R8 single: cmaes guard (pycma installed here, guard correctly inactive)", True)

# ---- R2 + R9: FB-CPR resume seeding reaches TrainConfig; selection_metric validated
_backup_argv = sys.argv
try:
    sys.argv = ["fb_cpr_train.py", "--resume-from", "/tmp/ckpt", "--initial-best-avg", "7.5",
                "--initial-best-success-rate", "0.42", "--initial-best-success-reward", "123.0"]
    _cpr_args = C.parse_args()
    sys.argv = ["fb_cpr_train.py"]
    _cpr_defaults = C.parse_args()
finally:
    sys.argv = _backup_argv
check("R2 parse_args: success-seeding flags parsed", _cpr_args.initial_best_success_rate == 0.42
      and _cpr_args.initial_best_success_reward == 123.0)
check("R2 parse_args: success-seeding defaults are -inf (opt-in guard in main)",
      _cpr_defaults.initial_best_success_rate == float("-inf")
      and _cpr_defaults.initial_best_success_reward == float("-inf"))
_cfg2 = F.TrainConfig(initial_best_avg_reward=_cpr_args.initial_best_avg,
                      initial_best_success_rate=_cpr_args.initial_best_success_rate,
                      initial_best_success_reward=_cpr_args.initial_best_success_reward)
check("R2 TrainConfig: seeded fields equal the CLI values",
      _cfg2.initial_best_success_rate == 0.42 and _cfg2.initial_best_success_reward == 123.0
      and _cfg2.initial_best_avg_reward == 7.5)
try:
    F.TrainConfig(selection_metric="reward")
    check("R9 TrainConfig(selection_metric='reward') raises", False, "no exception")
except ValueError as _exc:
    check("R9 TrainConfig(selection_metric='reward') raises", True, str(_exc)[:60])
check("R9 TrainConfig default selection_metric is 'success'", F.TrainConfig().selection_metric == "success")

# ---- R7: expert seed order (seed before reset) + global seeding before the expert loop
with open(os.path.join(REPO, "temp", "fb_cpr_train.py")) as _fh:
    _cpr_text = _fh.read()
_att = _cpr_text.index("attempts += 1")
check("R7 roll_out_expert: env.seed(seed+attempts) precedes env.reset()",
      _att < _cpr_text.index("env.seed(seed + attempts)", _att) < _cpr_text.index("obs = env.reset()", _att))
_main0 = _cpr_text.index("def main()")
check("R7 main: set_seed_everywhere runs before the expert-source loop",
      _main0 < _cpr_text.index("set_seed_everywhere(args.seed)", _main0)
      < _cpr_text.index("for task, pos_name in specs:", _main0))
check("R2 main wiring: TrainConfig receives both success seeds",
      "initial_best_success_rate=args.initial_best_success_rate" in _cpr_text
      and "initial_best_success_reward=args.initial_best_success_reward" in _cpr_text)

# ---- R10: _compute_fb_reward(None) = unknown slot/focus, height-only, cube A
_env10 = SO101LiftEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                      fb_train=True, evaluate=True, forced_cube_pos_idx=0, forced_cube_focus_idx=0)
_env10.reset(seed=0)
_obs10 = torch.zeros((2, 65), dtype=torch.float32)
_obs10[0, 31] = 0.22   # cube A in band
_obs10[1, 31] = 0.01   # cube A on table ...
_obs10[1, 49] = 0.22   # ... while cube B is in band: focus=None must still score A (low)
_got10 = _env10._compute_fb_reward(_obs10, None, None, None, None, 0).reshape(-1)
check("R10 cube_pos=None,target=0: no crash, height-only (band row = 1)",
      abs(float(_got10[0]) - 1.0) < 1e-3, f"got={[round(float(x), 4) for x in _got10]}")
check("R10 cube_focus=None scores cube A, not B",
      abs(float(_got10[1]) - exp_low) < 1e-3)
_env10.close()

# ---- R11: load_expert_episodes which= modes
with tempfile.TemporaryDirectory() as _td:
    _p = os.path.join(_td, "eps.npz")
    np.savez(_p, observations=np.zeros((90, 65), dtype=np.float32),
             physics=np.zeros((90, 38), dtype=np.float32), actions=np.zeros((90, 7), dtype=np.float32),
             ep_lengths=np.array([10, 50, 30]), cube_focus_idxs=np.zeros(90, dtype=np.int32),
             episode_ids=np.zeros(90, dtype=np.int32))
    _longest = [e.steps for e in LS.load_expert_episodes(_p, 2, 100, which="longest")]
    _first = [e.steps for e in LS.load_expert_episodes(_p, 2, 100, which="first")]
    check("R11 which='longest' -> [49, 29]", _longest == [49, 29], f"{_longest}")
    check("R11 which='first' -> [9, 49] (file order)", _first == [9, 49], f"{_first}")
    try:
        LS.load_expert_episodes(_p, 2, 100, which="bogus")
        check("R11 which='bogus' raises ValueError", False, "no exception")
    except ValueError:
        check("R11 which='bogus' raises ValueError", True)

# ---- R4: scoped cleanup only ever touches this process's run dir
import run_rl as RL  # noqa: E402
with tempfile.TemporaryDirectory() as _td:
    for _run in ("run_a", "run_b"):
        os.makedirs(os.path.join(_td, _run))
        for _n in (100, 200):
            for _sfx in ("zip", "pkl"):
                _pre = "rl_model" if _sfx == "zip" else "vecnormalize"
                with open(os.path.join(_td, _run, f"{_pre}_{_n}_steps.{_sfx}"), "w") as _fh:
                    _fh.write("x")
    _cfg_rl = {"LOG_DIR": _td}
    _removed = RL.clean_intermediate_checkpoints(_cfg_rl, run_dirs=["run_a"])
    check("R4 scoped cleanup empties only the target run dir",
          _removed == 4 and os.listdir(os.path.join(_td, "run_a")) == []
          and len(os.listdir(os.path.join(_td, "run_b"))) == 4,
          f"removed={_removed}")
    _removed2 = RL.clean_intermediate_checkpoints(_cfg_rl, run_dirs=["run_a", "run_b"])
    check("R4 len(run_dirs)!=1 deletes nothing",
          _removed2 == 0 and len(os.listdir(os.path.join(_td, "run_b"))) == 4)
    _removed3 = RL.clean_intermediate_checkpoints(_cfg_rl, run_dirs=[])
    check("R4 empty run_dirs deletes nothing",
          _removed3 == 0 and len(os.listdir(os.path.join(_td, "run_b"))) == 4)

print()
if FAILURES:
    print(f"SMOKE FAILED ({len(FAILURES)}): {FAILURES}")
    raise SystemExit(1)
print("PASS smoke_audit_fixes")
